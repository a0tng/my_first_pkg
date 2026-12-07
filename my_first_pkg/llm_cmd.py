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
    '시나리오 1 또는 A 구역은 room1, '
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
        payload = {'model': self.get_parameter('model').value,
                   'prompt': SYSTEM + '\n명령: ' + msg.data,
                   'format': 'json', 'stream': False}
        try:
            res = requests.post(OLLAMA_URL, json=payload, timeout=30)
            plan = json.loads(res.json()['response'])
        except Exception as e:
            self.get_logger().warn(f'LLM 실패: {e}')
            return
        if not isinstance(plan, dict):
            return

        scenario = plan.get('scenario')

        if not isinstance(scenario, str) or scenario not in ALLOWED:
            self.get_logger().warn(
                f'Invalid scenario: {plan}')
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