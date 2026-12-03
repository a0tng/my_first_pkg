import json
import requests
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

OLLAMA_URL = 'http://localhost:11434/api/generate'
SYSTEM = ('너는 로봇 명령 파서다. 반드시 JSON 한 개로만 답하라: '
          '{"action": "navigate|pick|place|stop", "target": "<이름 또는 null>"} '
          '모르면 {"action": "stop", "target": null}')
ALLOWED = {'navigate', 'pick', 'place', 'stop'}


class LlmCmd(Node):
    def __init__(self):
        super().__init__('llm_cmd')
        self.declare_parameter('model', 'llama3.2:3b')
        self.create_subscription(String, '/voice_cmd', self.on_cmd, 10)
        self.pub = self.create_publisher(String, '/mission_goal', 10)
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
        if plan.get('action') not in ALLOWED:            # 검증 = 실행 허가
            self.get_logger().warn(f'검증 탈락: {plan}')
            return
        self.pub.publish(String(data=json.dumps(plan, ensure_ascii=False)))
        self.get_logger().info(f'mission: {plan}')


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
