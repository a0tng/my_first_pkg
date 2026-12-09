import subprocess
import threading
import time
import json
import requests
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

OLLAMA_URL = 'http://localhost:11434/api/generate'
SYSTEM = (
    '너는 로봇 시나리오 선택 명령 파서다. '
    '반드시 JSON 한 개로만 답하라. '
    '시나리오 1, A 구역, 물체 잡기 또는 작업 시작 명령은 room1, '
    '시나리오 2 또는 B 구역은 room2로 판단한다. '
    '병을 가져오라는 명령은 room2와 bottle, '
    '컵을 가져오라는 명령은 room2와 cup으로 판단한다. '
    '출력 형식은 다음과 같다. '
    '{"scenario": "room1"} '
    '{"scenario": "room2", "target_class": "bottle"} '
    '{"scenario": "room2", "target_class": "cup"} '
    '명령이 불명확하면 {"scenario": null}로 답하라.'
)

ALLOWED = {'room1', 'room2'}

def normalize_scenario(raw):
    if not isinstance(raw, str):
        return None
    value = raw.strip().lower()
    if value in ('room1', 'a', 'a구역', 'a_zone', 'pick', 'scenario1'):
        return 'room1'
    if value in ('room2', 'b', 'b구역', 'b_zone', 'scenario2'):
        return 'room2'
    return None


def fallback_room1(text):
    # Deliberately narrower than Final's substring rules: do not initiate a
    # whole autonomous run on a negated, ambiguous, or C-only command.
    clean = ''.join(text.lower().split()).rstrip('.!。')
    return clean in {
        'a', 'room1', 'scenario1', '시나리오1', '시나리오1실행',
        '시나리오1시작', '시나리오1실행해', '시나리오1시작해',
        'a구역', 'a구역으로가', 'a구역으로이동해', 'a구역으로가줘',
        '작업시작', '작업시작해', '시작', '시작해', '물체잡기', '물체잡아',
    }


def start_ollama():
    try:
        res = requests.get('http://localhost:11434/api/tags', timeout=2)
        res.raise_for_status()
        return True
    except requests.RequestException:
        pass
    try:
        subprocess.Popen(['ollama', 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        print(f'Failed to start Ollama: {e}')
        return False
    for _ in range(20):
        try:
            res = requests.get('http://localhost:11434/api/tags', timeout=1)
            res.raise_for_status()
            return True
        except requests.RequestException:
            time.sleep(1)
    return False

class LlmCmd(Node):
    def __init__(self):
        super().__init__('llm_cmd')
        self.declare_parameter('model', 'llama3.2:3b')
        self.create_subscription(String, '/voice_cmd', self.on_cmd, 10)
        self.pub = self.create_publisher(String, '/scenario_selection', 10)
        self.get_logger().info('llm_cmd ready — Ollama가 떠 있어야 한다')

    def on_cmd(self, msg):
        text = msg.data.strip()
        if not text:
            return
        payload = {
            'model': self.get_parameter('model').value,
            'prompt': SYSTEM + '\n명령: ' + text,
            'format': 'json', 'stream': False,
            'keep_alive': '30m', 'options': {'temperature': 0.0},
        }
        plan = {}
        exact = ''.join(text.lower().split()).rstrip('.!。')
        scenario = ('room1' if exact in {
            'room1', 'scenario1', '시나리오1', '시나리오1실행',
            '시나리오1시작', '시나리오1실행해', '시나리오1시작해',
        } else None)
        if scenario == 'room1':
            self.get_logger().info('Explicit scenario 1 command recognized')
        if scenario is None:
            try:
                res = requests.post(OLLAMA_URL, json=payload, timeout=30)
                res.raise_for_status()
                parsed = json.loads(res.json()['response'])
                if isinstance(parsed, dict):
                    plan = parsed
                    scenario = normalize_scenario(plan.get('scenario'))
            except Exception as exc:
                self.get_logger().warn(f'LLM failed: {exc}')
        if scenario is None and fallback_room1(text):
            scenario = 'room1'
        if scenario not in ALLOWED:
            self.get_logger().warn(f'Invalid scenario: {text}')
            return

        if scenario == 'room2':
            target_class = plan.get('target_class', 'bottle')

            if target_class not in ('bottle', 'cup'):
                return

            command = f'room2:{target_class}'

        else:
            command = scenario

        deadline = time.monotonic() + 10.0

        while (
            rclpy.ok()
            and self.pub.get_subscription_count() == 0
        ):

            if time.monotonic() >= deadline:

                self.get_logger().error(
                    'Core subscriber unavailable'
                )

                return

            time.sleep(0.1)

        if not rclpy.ok():
            return

        self.pub.publish(
            String(data=command)
        )

        self.get_logger().info(
            f'Selected scenario: {command}')
        
    def terminal_input(self):
        print('\n=== Robot LLM Terminal ===')
        print('Type your command and press Enter.')
        while rclpy.ok():
            try:
                command = input('Robot > ').strip()
                if command:
                    self.on_cmd(String(data=command))
            except (EOFError, KeyboardInterrupt):
                break

def main():
    if not start_ollama():
        print('ollama 연결실패')
        return
    rclpy.init()
    node = LlmCmd()
    input_thread = threading.Thread(target=node.terminal_input, daemon=True)
    input_thread.start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()