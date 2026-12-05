import os
import json
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy
)

from sensor_msgs.msg import Image, CompressedImage
from std_msgs.msg import String
from cv_bridge import CvBridge
from ultralytics import YOLO, SAM


WEIGHT_DIR = os.path.expanduser('~/ai_weights')


class YoloSamDetect(Node):

    def __init__(self):
        super().__init__('yolo_sam_detect')

        # Parameters
        self.declare_parameter(
            'image_topic',
            '/pi_camera/image_raw/compressed'
        )
        self.declare_parameter('conf', 0.15)
        self.declare_parameter('target_class', '')
        self.declare_parameter('yolo_model', 'yolov8n.pt')
        self.declare_parameter('sam_model', 'sam2.1_t.pt')

        os.makedirs(WEIGHT_DIR, exist_ok=True)
        os.chdir(WEIGHT_DIR)

        # Models
        self.yolo = YOLO(
            self.get_parameter('yolo_model').value
        )

        self.sam = SAM(
            self.get_parameter('sam_model').value
        )

        self.bridge = CvBridge()

        # 최신 영상만 처리
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Camera Subscriber
        self.image_sub = self.create_subscription(
            CompressedImage,
            self.get_parameter('image_topic').value,
            self.on_image,
            qos
        )

        # Publishers
        self.image_pub = self.create_publisher(
            Image, '/yolo_sam/image', 1
        )

        self.mask_pub = self.create_publisher(
            Image, '/yolo_sam/mask', 1
        )

        self.detection_pub = self.create_publisher(
            String, '/yolo_sam/detection', 1
        )

        self.get_logger().info('YOLO + SAM2 ready')

    def on_image(self, msg):

        frame = self.bridge.compressed_imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )

        h, w = frame.shape[:2]

        annotated = frame.copy()
        mask = np.zeros((h, w), dtype=np.uint8)

        # 기본값: 인식 실패
        detection = {
            'valid': False,
            'frame_id': msg.header.frame_id,
            'stamp': {
                'sec': msg.header.stamp.sec,
                'nanosec': msg.header.stamp.nanosec
            }
        }

        target_class = self.get_parameter(
            'target_class'
        ).value

        # 1. YOLO Detection
        results = self.yolo(
            frame,
            imgsz=960,
            conf=self.get_parameter('conf').value,
            verbose=False
        )

        self.get_logger().info(
            str([(self.yolo.names[int(b.cls.item())], 
                 round(float(b.conf.item()), 3))
                 for b in results[0].boxes]), throttle_duration_sec=1.0
        )

        candidates = []

        for box in results[0].boxes:

            cls_id = int(box.cls.item())
            cls_name = self.yolo.names[cls_id]

            if target_class and cls_name != target_class:
                continue

            candidates.append(box)

        # 시험 단계: 신뢰도가 가장 높은 물체 선택
        if candidates:

            box = max(
                candidates,
                key=lambda b: float(b.conf.item())
            )

            cls_id = int(box.cls.item())
            cls_name = self.yolo.names[cls_id]
            confidence = float(box.conf.item())

            bbox = box.xyxy[0].cpu().numpy().tolist()

            x1, y1, x2, y2 = map(int, bbox)

            # 2. SAM2 Segmentation
            sam_results = self.sam(
                frame,
                bboxes=[bbox],
                verbose=False
            )

            masks = sam_results[0].masks

            if masks is not None and len(masks.data):

                raw_mask = (
                    masks.data[0]
                    .cpu()
                    .numpy() > 0.5
                ).astype(np.uint8)

                # 원본 영상과 Mask 크기 확인
                if raw_mask.shape == (h, w):
                    mask = raw_mask * 255

                else:
                    # 원본 픽셀 좌표의 polygon 사용
                    polygon = masks.xy[0]

                    if len(polygon) >= 3:
                        cv2.fillPoly(
                            mask,
                            [np.round(polygon).astype(np.int32)],
                            255
                        )

                # 3. Mask 중심점 계산
                ys, xs = np.where(mask > 0)

                if len(xs) > 0:

                    cx = float(np.mean(xs))
                    cy = float(np.mean(ys))

                    # 4. Mask Overlay
                    overlay = annotated.copy()
                    overlay[mask > 0] = (0, 255, 0)

                    annotated = cv2.addWeighted(
                        annotated, 0.5,
                        overlay, 0.5,
                        0
                    )

                    # Bounding Box
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2
                    )

                    # Mask Center
                    cv2.circle(
                        annotated,
                        (int(cx), int(cy)),
                        5,
                        (0, 0, 255),
                        -1
                    )

                    label = (
                        f'{cls_name} {confidence:.2f}'
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(15, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

                    # 5. Detection Data
                    detection.update({
                        'valid': True,
                        'class': cls_name,
                        'confidence': confidence,
                        'bbox': bbox,
                        'u': cx,
                        'v': cy,
                        'mask_area': int(len(xs)),
                        'width': w,
                        'height': h
                    })

        # 6. Detection Publish
        self.detection_pub.publish(
            String(data=json.dumps(detection))
        )

        # 7. Annotated Image Publish
        image_msg = self.bridge.cv2_to_imgmsg(
            annotated,
            encoding='bgr8'
        )

        image_msg.header = msg.header
        self.image_pub.publish(image_msg)

        # 8. Mask Publish
        mask_msg = self.bridge.cv2_to_imgmsg(
            mask,
            encoding='mono8'
        )

        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)


def main(args=None):

    rclpy.init(args=args)
    node = YoloSamDetect()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()