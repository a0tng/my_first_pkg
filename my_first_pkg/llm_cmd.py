import json
import requests
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

OLLAMA_URL = 'http://localhost:11434/api/generate'
SYSTEM = (
    '너는 로봇 시나리오 선택 명령 파서다. '
    '반드시 JSON 한 개로만 답하라. '
    '시나리오 1 또는 A 구역의 작업은 room1, '
    '시나리오 2 또는 B 구역의 작업은 room2로 판단한다. '
    '명령이 불명확하면 null로 답하라. '
    '출력 형식: {"scenario": "room1"} '
    '또는 {"scenario": "room2"} '
    '또는 {"scenario": null}'
)

ALLOWED = {'room1', 'room2'}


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

        self.pub.publish(String(data=scenario))

        self.get_logger().info(
            f'Selected scenario: {scenario}')

def main():
    rclpy.init()
    node = LlmCmd()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()


if __name__ == '__main__':
    main()
