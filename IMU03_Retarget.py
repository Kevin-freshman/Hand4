"""
DexHand2.0 (dex_hand_asm1_v5) 接收端：
- UDP 接收 hand_capture_sender.py 的五指弯曲度
- 串口/蓝牙接收多路 IMU901（0xEE 封包 + 回退解码）
- MuJoCo 加载 model(1).xml，mocap 驱动整手位姿，16 关节重定向

模型路径（相对本脚本）: ../model(1).xml
"""
import json
import os
import socket
import struct
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import serial
from serial.tools import list_ports

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR.parent
MODEL_XML = PACKAGE_DIR / "model(1).xml"

# -----------------------------------------------------------------------------
# 0. IMU 解码器 (与 imu02.py 一致，用于串口 IMU 数据)
# -----------------------------------------------------------------------------
class IMU901Decoder:
    UP_BYTE1 = 0x55
    UP_BYTE2 = 0x55
    UP_BYTE2_ACK = 0xAF
    UP_ATTITUDE = 0x01
    UP_QUAT = 0x02
    UP_GYROACCDATA = 0x03
    UP_MAGDATA = 0x04
    UP_BARODATA = 0x05
    UP_D03DATA = 0x06
    GYRO_FSR_TABLE = [250, 500, 1000, 2000]
    ACC_FSR_TABLE = [2, 4, 8, 16]

    def __init__(self, gyro_fsr_index=3, acc_fsr_index=1):
        self.gyro_fsr = self.GYRO_FSR_TABLE[gyro_fsr_index]
        self.acc_fsr = self.ACC_FSR_TABLE[acc_fsr_index]
        self.state = 'waitForStartByte1'
        self.cksum = 0
        self.data_index = 0
        self.packet = {'startByte1': 0, 'startByte2': 0, 'msgID': 0,
                       'dataLen': 0, 'data': bytearray(28), 'checkSum': 0}
        self.attitude = {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0}
        self.quaternion = {'q0': 0.0, 'q1': 0.0, 'q2': 0.0, 'q3': 0.0}
        self.gyroAcc = {'acc': [0, 0, 0], 'gyro': [0, 0, 0],
                        'accG': [0.0, 0.0, 0.0], 'gyroDps': [0.0, 0.0, 0.0]}
        self.mag = {'mag': [0, 0, 0], 'temp': 0.0}
        self.baro = {'pressure': 0, 'altitude': 0, 'temp': 0.0}
        self.ioStatus = {'d03data': [0, 0, 0, 0]}
        self.latest_packet = None

    def feed(self, byte: int) -> dict | None:
        ch = byte & 0xFF
        if self.state == 'waitForStartByte1':
            if ch == self.UP_BYTE1:
                self.state = 'waitForStartByte2'
                self.packet['startByte1'] = ch
                self.cksum = ch
            else:
                self.cksum = ch
            return None
        elif self.state == 'waitForStartByte2':
            if ch in (self.UP_BYTE2, self.UP_BYTE2_ACK):
                self.state = 'waitForMsgID'
                self.packet['startByte2'] = ch
                self.cksum = (self.cksum + ch) & 0xFF
            else:
                self.state = 'waitForStartByte1'
            return None
        elif self.state == 'waitForMsgID':
            self.packet['msgID'] = ch
            self.state = 'waitForDataLength'
            self.cksum = (self.cksum + ch) & 0xFF
            return None
        elif self.state == 'waitForDataLength':
            if ch <= 28:
                self.packet['dataLen'] = ch
                self.data_index = 0
                self.state = 'waitForData' if ch > 0 else 'waitForChksum'
                self.cksum = (self.cksum + ch) & 0xFF
            else:
                self.state = 'waitForStartByte1'
            return None
        elif self.state == 'waitForData':
            self.packet['data'][self.data_index] = ch
            self.data_index += 1
            self.cksum = (self.cksum + ch) & 0xFF
            if self.data_index == self.packet['dataLen']:
                self.state = 'waitForChksum'
            return None
        elif self.state == 'waitForChksum':
            if self.cksum == ch:
                self.packet['checkSum'] = ch
                self.latest_packet = self.packet.copy()
                self._parse_packet()
                self.state = 'waitForStartByte1'
                return self._get_result_dict()
            self.state = 'waitForStartByte1'
            return None

    @staticmethod
    def _to_signed16(u: int) -> int:
        return u - 65536 if u > 32767 else u

    def _parse_packet(self):
        data = self.packet['data']
        msgID = self.packet['msgID']
        if msgID == self.UP_ATTITUDE:
            self.attitude['roll'] = self._to_signed16((data[1] << 8) | data[0]) / 32768.0 * 180
            self.attitude['pitch'] = self._to_signed16((data[3] << 8) | data[2]) / 32768.0 * 180
            self.attitude['yaw'] = self._to_signed16((data[5] << 8) | data[4]) / 32768.0 * 180
        elif msgID == self.UP_QUAT:
            self.quaternion['q0'] = self._to_signed16((data[1] << 8) | data[0]) / 32768.0
            self.quaternion['q1'] = self._to_signed16((data[3] << 8) | data[2]) / 32768.0
            self.quaternion['q2'] = self._to_signed16((data[5] << 8) | data[4]) / 32768.0
            self.quaternion['q3'] = self._to_signed16((data[7] << 8) | data[6]) / 32768.0
        elif msgID == self.UP_GYROACCDATA:
            for i in range(3):
                self.gyroAcc['acc'][i] = self._to_signed16((data[2*i+1] << 8) | data[2*i])
                self.gyroAcc['gyro'][i] = self._to_signed16((data[2*i+7] << 8) | data[2*i+6])
            for i in range(3):
                self.gyroAcc['accG'][i] = self.gyroAcc['acc'][i] / 32768.0 * self.acc_fsr
                self.gyroAcc['gyroDps'][i] = self.gyroAcc['gyro'][i] / 32768.0 * self.gyro_fsr
        elif msgID == self.UP_MAGDATA:
            for i in range(3):
                self.mag['mag'][i] = (data[2*i+1] << 8) | data[2*i]
            self.mag['temp'] = ((data[7] << 8) | data[6]) / 100.0
        elif msgID == self.UP_BARODATA:
            self.baro['pressure'] = struct.unpack('<i', data[0:4])[0]
            self.baro['altitude'] = struct.unpack('<i', data[4:8])[0]
            self.baro['temp'] = ((data[9] << 8) | data[8]) / 100.0
        elif msgID == self.UP_D03DATA:
            for i in range(4):
                self.ioStatus['d03data'][i] = (data[2*i+1] << 8) | data[2*i]

    def _get_result_dict(self):
        return {
            'msgID': self.packet['msgID'],
            'attitude': self.attitude.copy(),
            'quaternion': self.quaternion.copy(),
            'gyroAcc': self.gyroAcc.copy(),
            'mag': self.mag.copy(),
            'baro': self.baro.copy(),
            'ioStatus': self.ioStatus.copy()
        }

# -----------------------------------------------------------------------------
# 0b. 多 IMU 智能封包解析器与四元数数学库 (新增)
# -----------------------------------------------------------------------------
class MultiIMUParser:
    """解析 Arduino 发送的 [0xEE, 0xEE, ID, ...原始数据...] 包"""
    def __init__(self, decoders):
        self.decoders = decoders
        self.state = 0
        self.current_id = 0
        self.payload_len = 0
        self.idx = 0
        self.buffer = bytearray()
        self.seen_wrapper = False

    def reset(self):
        self.state = 0
        self.current_id = 0
        self.payload_len = 0
        self.idx = 0
        self.buffer = bytearray()
        self.seen_wrapper = False

    def feed(self, b: int):
        if self.state == 0:
            if b == 0xEE:
                self.state = 1
                self.seen_wrapper = True
        elif self.state == 1:
            if b == 0xEE:
                self.state = 2
                self.seen_wrapper = True
            else:
                self.state = 0
        elif self.state == 2:
            self.current_id = b
            self.seen_wrapper = True
            self.state = 3
        elif self.state == 3: # 接收原始数据头 1 (0x55)
            self.buffer = bytearray([b])
            self.seen_wrapper = True
            self.state = 4
        elif self.state == 4: # 接收原始数据头 2
            self.buffer.append(b)
            self.seen_wrapper = True
            self.state = 5
        elif self.state == 5: # 接收 msgID
            self.buffer.append(b)
            self.seen_wrapper = True
            self.state = 6
        elif self.state == 6: # 接收 dataLen
            self.buffer.append(b)
            self.payload_len = b
            self.idx = 0
            self.seen_wrapper = True
            self.state = 7 if self.payload_len > 0 else 8
        elif self.state == 7: # 接收 payload
            self.buffer.append(b)
            self.idx += 1
            self.seen_wrapper = True
            if self.idx == self.payload_len:
                self.state = 8
        elif self.state == 8: # 接收 checksum 并提交
            self.buffer.append(b)
            res = None
            if self.current_id in self.decoders:
                for byte_val in self.buffer:
                    r = self.decoders[self.current_id].feed(byte_val)
                    if r is not None:
                        res = r
            self.state = 0
            return self.current_id, res
        return None, None

def reset_all_parsers():
    for decoder in decoders.values():
        decoder.state = 'waitForStartByte1'
        decoder.cksum = 0
        decoder.data_index = 0
    multi_parser.reset()

def blend_quat(current_q: np.ndarray, target_q: np.ndarray, alpha: float) -> np.ndarray:
    """对四元数做符号对齐后的一阶平滑，降低姿态抖动。"""
    q = target_q.copy()
    n = np.linalg.norm(q)
    if n <= 0:
        return current_q
    q /= n
    if np.dot(current_q, q) < 0:
        q = -q
    out = (1.0 - alpha) * current_q + alpha * q
    n2 = np.linalg.norm(out)
    if n2 > 0:
        out /= n2
    return out

def process_imu_result(imu_id, result):
    """统一处理解析后的 IMU 数据，便于兼容多种输入流格式。"""
    global first_attitude, prev_roll_u, prev_pitch_u, prev_yaw_u
    global current_quat, last_acc_time, current_velocity, current_position
    global quat_imu2, quat_imu3
    global wrist_packets_window, last_wrist_packet_time

    if result is None:
        return

    # 主姿态IMU(ID=2) 始终工作；食指两颗IMU仅在 finger_imu_enabled 时参与控制
    if imu_id in (IMU_ID_FINGER_ROOT, IMU_ID_FINGER_TIP) and (not finger_imu_enabled):
        return

    if imu_id == IMU_ID_WRIST:
        if result['msgID'] == IMU901Decoder.UP_ATTITUDE:
            wrist_packets_window += 1
            last_wrist_packet_time = time.perf_counter()
            if WRIST_USE_QUAT_ONLY:
                return
            r = result['attitude']
            if first_attitude:
                roll_u, pitch_u, yaw_u = r['roll'], r['pitch'], r['yaw']
                prev_roll_u, prev_pitch_u, prev_yaw_u = roll_u, pitch_u, yaw_u
                first_attitude = False
            else:
                roll_u = unwrap_angle_deg(r['roll'], prev_roll_u)
                pitch_u = unwrap_angle_deg(r['pitch'], prev_pitch_u)
                yaw_u = unwrap_angle_deg(r['yaw'], prev_yaw_u)
                prev_roll_u, prev_pitch_u, prev_yaw_u = roll_u, pitch_u, yaw_u

            roll_n = normalize_angle_180(roll_u)
            pitch_n = normalize_angle_180(pitch_u)
            yaw_n = normalize_angle_180(yaw_u)

            if abs(pitch_n) <= GIMBAL_LOCK_PITCH_DEG:
                _roll = np.radians(roll_n)
                _pitch = np.radians(pitch_n)
                _yaw = np.radians(yaw_n)
                cr, sr = np.cos(_roll / 2), np.sin(_roll / 2)
                cp, sp = np.cos(_pitch / 2), np.sin(_pitch / 2)
                cy, sy = np.cos(_yaw / 2), np.sin(_yaw / 2)
                target_q = np.array([
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy
                ])
                current_quat[:] = blend_quat(current_quat, target_q, WRIST_QUAT_ALPHA)

        elif result['msgID'] == IMU901Decoder.UP_QUAT:
            wrist_packets_window += 1
            last_wrist_packet_time = time.perf_counter()
            q = result['quaternion']
            target_q = np.array([q['q0'], q['q1'], q['q2'], q['q3']])
            current_quat[:] = blend_quat(current_quat, target_q, WRIST_QUAT_ALPHA)

        elif result['msgID'] == IMU901Decoder.UP_GYROACCDATA:
            if not WRIST_ENABLE_POSITION_FROM_ACC:
                return
            acc_g = result['gyroAcc']['accG']
            gyro = result['gyroAcc']['gyroDps']
            acc_ms2 = np.array(acc_g) * 9.81
            acc_world = quat_rotate_vector(current_quat, acc_ms2)
            linear_acc = acc_world - GRAVITY_WORLD
            acc_mag_g = np.linalg.norm(acc_g)
            gyro_mag_dps = np.linalg.norm(gyro)
            is_still = (ACC_MAG_STILL_MIN <= acc_mag_g <= ACC_MAG_STILL_MAX and
                        gyro_mag_dps < GYRO_MAG_STILL_DEG)

            t = time.perf_counter()
            if last_acc_time is not None:
                dt = t - last_acc_time
                if 0 < dt < 0.5:
                    if is_still:
                        current_velocity[:] = 0.0
                    else:
                        current_velocity += linear_acc * dt * MOTION_SPEED_FACTOR
                        current_velocity *= POSITION_DRIFT_DAMP
                        current_position += current_velocity * dt
            last_acc_time = t

    elif imu_id == IMU_ID_FINGER_ROOT:
        if result['msgID'] == IMU901Decoder.UP_QUAT:
            q = result['quaternion']
            quat_imu2[:] = [q['q0'], q['q1'], q['q2'], q['q3']]
            n = np.linalg.norm(quat_imu2)
            if n > 0:
                quat_imu2 /= n

    elif imu_id == IMU_ID_FINGER_TIP:
        if result['msgID'] == IMU901Decoder.UP_QUAT:
            q = result['quaternion']
            quat_imu3[:] = [q['q0'], q['q1'], q['q2'], q['q3']]
            n = np.linalg.norm(quat_imu3)
            if n > 0:
                quat_imu3 /= n

def quat_multiply(q1, q2):
    """四元数乘法 q_res = q1 * q2 (格式: [w, x, y, z])"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def quat_to_euler(q):
    """将四元数转为欧拉角 (返回 degrees: roll, pitch, yaw)"""
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.sign(sinp) * np.pi / 2
    else:
        pitch = np.arcsin(sinp)
        
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.degrees(roll), np.degrees(pitch), np.degrees(yaw)

# -----------------------------------------------------------------------------
# 1. Socket 配置
# -----------------------------------------------------------------------------
UDP_IP = "127.0.0.1"
UDP_PORT = 9999
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
sock.setblocking(False)

# -----------------------------------------------------------------------------
# 1b. 串口配置 (IMU)
# -----------------------------------------------------------------------------
# 【已修改为蓝牙无线接收 - ATK-MO340P HC-06】
# 与 Arduino/imu901_multi.ino 配套：
# - 调试阶段（USB直连电脑）：COM8
# - 运行阶段（HC-06 蓝牙）：COM7
IMU_LINK_MODE = 'USB_DEBUG'   # 可选: 'USB_DEBUG' 或 'BT_HC06' 
if IMU_LINK_MODE == 'USB_DEBUG':
    IMU_PORT = 'COM8'
    IMU_PORT_FALLBACK = ['COM7', 'COM11', 'COM10', 'COM12', 'COM15']
else:
    IMU_PORT = 'COM7'
    IMU_PORT_FALLBACK = ['COM8', 'COM11', 'COM10', 'COM12', 'COM15']
IMU_BAUD = 115200
IMU_RECONNECT_INTERVAL = 2.0
IMU_PORT_PROBE_SECONDS = 5.0
IMU_NO_DATA_RECONNECT_SECONDS = 3.0
IMU_NO_DATA_RECONNECT_SECONDS_USB = 3.0
IMU_RECONNECT_ON_NO_DATA_USB = False
ser = None

# 【实例化 3 个解码器和 1 个智能封包解析器】
decoders = {
    1: IMU901Decoder(), # IMU_ID=1（当前接线用于食指一端）
    2: IMU901Decoder(), # IMU_ID=2（当前接线用于整手姿态）
    3: IMU901Decoder()  # IMU_ID=3（当前接线用于食指另一端）
}
multi_parser = MultiIMUParser(decoders)

# 按当前接线定义 ID 映射（以功能命名，避免 IMU01/02/03 语义混淆）：
# - 主姿态IMU（控制整手姿态）: Serial2 -> ID=2
# - 食指根部IMU: Serial1 -> ID=1
# - 食指末端IMU: Serial3 -> ID=3
IMU_ID_MAIN_HAND = 2
IMU_ID_INDEX_ROOT = 1
IMU_ID_INDEX_TIP = 3
# 兼容旧变量名
IMU_ID_WRIST = IMU_ID_MAIN_HAND
IMU_ID_FINGER_ROOT = IMU_ID_INDEX_ROOT
IMU_ID_FINGER_TIP = IMU_ID_INDEX_TIP

# 主姿态IMU 稳定性参数：优先使用四元数，抑制欧拉角抖动与突变
WRIST_USE_QUAT_ONLY = True
WRIST_QUAT_ALPHA = 0.22
WRIST_ENABLE_POSITION_FROM_ACC = False

active_imu_port = None
last_reconnect_try = 0.0
last_bt_stat_time = time.perf_counter()
bt_bytes_total = 0
bt_bytes_window = 0
bt_link_stable = False
last_imu_rx_time = 0.0
wrapped_mode_locked = False
wrist_packets_window = 0
last_wrist_packet_time = 0.0
last_data_stall_warn_time = 0.0
last_reconnect_due_stall_time = 0.0

# 分级看门狗：避免“假死不恢复”与“频繁重连抖动”
STALL_WARN_SECONDS = 2.0
STALL_RECONNECT_SECONDS_USB = 8.0
STALL_RECONNECT_SECONDS_BT = 5.0
STALL_RECONNECT_COOLDOWN = 6.0

def get_imu_candidate_ports():
    """构建串口尝试列表：按配置优先级尝试，避免误连无关串口。"""
    if IMU_LINK_MODE == 'USB_DEBUG':
        # USB 调试模式固定端口，避免“误切到其他串口”导致看似随机卡顿
        return [IMU_PORT]
    candidates = []
    if IMU_PORT:
        candidates.append(IMU_PORT)
    candidates.extend(IMU_PORT_FALLBACK)
    existing_ports = [p.device for p in list_ports.comports()]
    candidates.extend(existing_ports)
    # 去重并保序
    seen = set()
    ordered = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered

def connect_imu_serial():
    global ser, bt_link_stable, active_imu_port, last_imu_rx_time, wrapped_mode_locked, last_wrist_packet_time
    reset_all_parsers()
    candidate_ports = get_imu_candidate_ports()
    if not candidate_ports:
        ser = None
        active_imu_port = None
        bt_link_stable = False
        print("[IMU] 未发现可用串口，将继续运行 MuJoCo（仅手指驱动），并在后台自动重连。")
        return

    for port in candidate_ports:
        try:
            # 115200, 8N1, 无流控, timeout=0（非阻塞，纯二进制高速透传）
            test_ser = serial.Serial(
                port=port,
                baudrate=IMU_BAUD,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0,
                xonxoff=False,
                rtscts=False,
                dsrdtr=False
            )
            # 蓝牙虚拟串口打开后先做唤醒，避免首包长时间延迟
            test_ser.flushInput()
            test_ser.flushOutput()
            if IMU_LINK_MODE != 'USB_DEBUG':
                test_ser.write(b'\x00')
                test_ser.flush()
            #time.sleep(0.1)

            # 打开后先做探活；即使探活阶段无数据，也进入主循环持续读取
            probe_deadline = time.perf_counter() + IMU_PORT_PROBE_SECONDS
            probed = bytearray()
            while time.perf_counter() < probe_deadline:
                chunk = test_ser.read(1024)
                if chunk:
                    probed.extend(chunk)
                    if len(probed) >= 16:
                        break
                else:
                    time.sleep(0.0001)

            if len(probed) > 0 or True:
                ser = test_ser
                active_imu_port = port
                bt_link_stable = True
                last_imu_rx_time = time.perf_counter()
                last_wrist_packet_time = last_imu_rx_time
                wrapped_mode_locked = False
                print(f"[IMU] 串口已连接: {active_imu_port} @ {IMU_BAUD}，模式={IMU_LINK_MODE}，探活阶段收到 {len(probed)} 字节。")
                # 将探活期间收到的数据仅用于“预热解析器状态”。
                # 注意：此时后续姿态变量/函数尚未完全进入主循环时序，避免在这里做控制量更新。
                for b in probed:
                    imu_id, result = multi_parser.feed(b)
                    if result is not None:
                        wrapped_mode_locked = True
                    elif not wrapped_mode_locked:
                        fallback_result = decoders[IMU_ID_WRIST].feed(b)
                return

            test_ser.close()
            print(f"[IMU] 串口 {port} 打开成功但无 IMU 数据，继续尝试其他端口...")
        except Exception:
            continue

    ser = None
    active_imu_port = None
    bt_link_stable = False
    print(f"[IMU] 串口打开失败，候选端口={candidate_ports}，将在后台自动重连。")

connect_imu_serial()
print(f"接收端已启动: UDP 端口 {UDP_PORT} (手指) + HC-06蓝牙串口 {IMU_PORT} (IMU)")
print("[IMU] 已按 imu901_multi.ino 协议接收：0xEE 0xEE + IMU_ID + 原始IMU901帧。")
print("[IMU] 兼容回退已启用：未检测到封包头时，按主姿态IMU(ID=2)原始流回退解码。")
print(f"[IMU] 当前ID映射: MAIN_HAND={IMU_ID_MAIN_HAND}, INDEX_ROOT={IMU_ID_INDEX_ROOT}, INDEX_TIP={IMU_ID_INDEX_TIP}")
print(f"[IMU] 当前无数据重连阈值: {IMU_NO_DATA_RECONNECT_SECONDS_USB if IMU_LINK_MODE == 'USB_DEBUG' else IMU_NO_DATA_RECONNECT_SECONDS:.0f}s")
if IMU_LINK_MODE == 'USB_DEBUG' and not IMU_RECONNECT_ON_NO_DATA_USB:
    print("[IMU] USB_DEBUG 已启用: 关闭无数据自动重连，仅串口异常/断开时重连。")

# -----------------------------------------------------------------------------
# 2. 场景构建（与 move.py 一致：mocap 基座驱动整手，直接写 mocap_pos/mocap_quat）
# -----------------------------------------------------------------------------
def build_scene_xml(original_xml_path):
    """动态构建场景：手放入 mocap 体，可直接驱动位姿；加入地面、光源与参照系"""
    tree = ET.parse(original_xml_path)
    root = tree.getroot()
    worldbody = root.find('worldbody')
    if worldbody is None:
        worldbody = ET.SubElement(root, 'worldbody')
    hand_mocap = ET.Element('body', {'name': 'hand_mocap', 'mocap': 'true', 'pos': '0 0 0.2'})
    for child in list(worldbody):
        hand_mocap.append(child)
        worldbody.remove(child)
    worldbody.append(hand_mocap)
    ET.SubElement(worldbody, 'geom', {
        'name': 'floor', 'type': 'plane', 'size': '5 5 0.1',
        'rgba': '0.7 0.7 0.7 1', 'pos': '0 0 0', 'solref': '0.02 0.5'
    })
    ET.SubElement(worldbody, 'light', {
        'dir': '0 0 -1', 'directional': 'true', 'pos': '0 0 3', 'castshadow': 'true'
    })
    ET.SubElement(worldbody, 'geom', {
        'name': 'ground_plane', 'type': 'box', 'size': '0.5 0.5 0.004', 'pos': '0 0 -0.004',
        'rgba': '0.88 0.88 0.92 0.7', 'contype': '0', 'conaffinity': '0'
    })
    ET.SubElement(worldbody, 'geom', {
        'name': 'axis_x', 'type': 'capsule', 'fromto': '0 0 0 0.35 0 0', 'size': '0.004',
        'rgba': '1 0.2 0.2 1', 'contype': '0', 'conaffinity': '0'
    })
    ET.SubElement(worldbody, 'geom', {
        'name': 'axis_y', 'type': 'capsule', 'fromto': '0 0 0 0 0.35 0', 'size': '0.004',
        'rgba': '0.2 0.8 0.2 1', 'contype': '0', 'conaffinity': '0'
    })
    ET.SubElement(worldbody, 'geom', {
        'name': 'axis_z', 'type': 'capsule', 'fromto': '0 0 0 0 0 0.35', 'size': '0.004',
        'rgba': '0.2 0.2 1 1', 'contype': '0', 'conaffinity': '0'
    })
    return ET.tostring(root, encoding='unicode')

_HAND_XML = str(MODEL_XML)
if not MODEL_XML.is_file():
    raise FileNotFoundError(f"未找到 MuJoCo 模型: {_HAND_XML}")

os.chdir(PACKAGE_DIR)
try:
    xml_string = build_scene_xml(_HAND_XML)
    model = mujoco.MjModel.from_xml_string(xml_string)
except Exception as e:
    raise RuntimeError(f"无法加载 DexHand2.0 模型 ({_HAND_XML}): {e}") from e

model.opt.timestep = 3e-3
model.opt.iterations = 200
model.opt.gravity = [0, 0, -9.81]
data = mujoco.MjData(model)

# DexHand2.0: 拇指 J1-J4，食/中/无名/小 各 J5-J7 / J8-J10 / J11-J13 / J14-J16
joint_names = [f'J{i}' for i in range(1, 17)]
actuator_names = [f'motor_{name}' for name in joint_names]
joint_ids = [model.joint(name).id for name in joint_names]
joint_qposadr = [model.jnt_qposadr[model.joint(name).id] for name in joint_names]
joint_dofadr = [model.jnt_dofadr[model.joint(name).id] for name in joint_names]
actuator_ids = [model.actuator(name).id for name in actuator_names]

mocap_id = 0
assert model.nmocap >= 1, "场景须包含 mocap 体"
MOCAP_BASE_POS = np.array([0.0, 0.0, 0.2])

current_position = np.zeros(3)
current_velocity = np.zeros(3)
current_quat = np.array([1.0, 0.0, 0.0, 0.0])

# 新增：记录另外两个 IMU 的四元数
quat_imu2 = np.array([1.0, 0.0, 0.0, 0.0])
quat_imu3 = np.array([1.0, 0.0, 0.0, 0.0])

GRAVITY_WORLD = np.array([0.0, 0.0, 9.81])
last_acc_time = None
POSITION_DRIFT_DAMP = 0.9990
POSITION_SCALE = 0.02
MOTION_SPEED_FACTOR = 0.06   # 位移速度缩放，0.6 表示比原速慢 40%
# 静止判定：用于零速修正(ZUPT)，抑制静止漂移
ACC_MAG_STILL_MIN, ACC_MAG_STILL_MAX = 0.92, 1.08   # 加速度模长约 1g 视为静止
GYRO_MAG_STILL_DEG = 3.0                             # 角速度模长低于此(°/s)视为无转动

def quat_rotate_vector(q, v):
    """四元数 q=(w,x,y,z) 旋转向量 v，返回世界系下的向量"""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        (1 - 2*(y*y + z*z))*v[0] + 2*(x*y - w*z)*v[1] + 2*(x*z + w*y)*v[2],
        2*(x*y + w*z)*v[0] + (1 - 2*(x*x + z*z))*v[1] + 2*(y*z - w*x)*v[2],
        2*(x*z - w*y)*v[0] + 2*(y*z + w*x)*v[1] + (1 - 2*(x*x + y*y))*v[2]
    ])

print(f"[DexHand2.0] 已加载 mocap 场景 ({MODEL_XML.name})，16 DOF，根位姿由 mocap 驱动")

# -----------------------------------------------------------------------------
# 3. 映射逻辑：5 维人手弯曲 -> 16 关节（拇指 4 + 四指各 3）
# human_finger_flexions: [thumb, index, middle, ring, pinky]
# 与 hand_capture_sender.py 一致：0=伸直，1=弯曲
# -----------------------------------------------------------------------------
# 拇指弯曲符号（与四指独立标定）
THUMB_FLEX_SIGN = -1.0

# model(1).xml 四指弯曲关节符号（hand_capture_sender: flex↑ = 向掌心卷曲）
# 掌指 MCP（指根弯曲）  食指 J6(+Z)  中指 J9(-Z)  无名指 J12(-Z)  小指 J15(-Z)
# 指尖 DIP            食指 J7(+Z)  中指 J10(+Z) 无名指 J13(+Z) 小指 J16(+Z)
# 说明：axis 为 -Z 的 MCP 与 axis 为 +Z 的 MCP 需同为负 qpos 才能同向卷曲；
#       食指 J7 相对 J6 有 180° 连杆翻转，DIP 亦取负号。
_FOUR_FINGER_MCP_SIGN = (-1.0, -1.0, -1.0, -1.0)
_FOUR_FINGER_DIP_SIGN = (-1.0, -1.0, -1.0, -1.0)


def retarget_human_to_robot(human_finger_flexions, distal_threshold=0.3):
    target_qpos = np.zeros(model.nq)
    max_proximal = 1.4
    max_distal = 1.1

    def get_staggered_flexion(f_val):
        proximal_angle = f_val * max_proximal
        if f_val < distal_threshold:
            distal_angle = 0.0
        else:
            progress = (f_val - distal_threshold) / (1.0 - distal_threshold)
            distal_angle = progress * max_distal
        return proximal_angle, distal_angle

    q = joint_qposadr

    f_thumb = human_finger_flexions[0]
    ts = THUMB_FLEX_SIGN
    target_qpos[q[0]] = f_thumb * 0.15 * ts
    target_qpos[q[1]] = f_thumb * 0.25 * ts
    target_qpos[q[2]] = f_thumb * (-0.9) * ts
    target_qpos[q[3]] = f_thumb * 0.65 * ts

    four_flex = human_finger_flexions[1:5]
    # J5/J8 根部外展保持 0；J11/J14 沿用原侧向微调
    root_qadr = (q[4], q[7], q[10], q[13])
    root_bias = (0.0, 0.0, -0.1, -0.1)
    mcp_qadr = (q[5], q[8], q[11], q[14])
    dip_qadr = (q[6], q[9], q[12], q[15])

    for i, f_val in enumerate(four_flex):
        p_angle, d_angle = get_staggered_flexion(f_val)
        target_qpos[root_qadr[i]] = root_bias[i]
        target_qpos[mcp_qadr[i]] = _FOUR_FINGER_MCP_SIGN[i] * p_angle
        target_qpos[dip_qadr[i]] = _FOUR_FINGER_DIP_SIGN[i] * d_angle

    return target_qpos

# -----------------------------------------------------------------------------
# 4. 主循环
# -----------------------------------------------------------------------------
current_flexions = [0.0, 0.0, 0.0, 0.0, 0.0]
first_quat_update = True

# 全局控制模式：'CAMERA' 或 'IMU'
current_mode = 'CAMERA'
finger_imu_enabled = False
target_index_flexion_imu = 0.0 
last_finger_print_time = 0.0
SHOW_FINGER_STREAM = False

def key_callback(keycode):
    """处理 MuJoCo 窗口内的键盘事件，实现多模态切换"""
    global current_mode, finger_imu_enabled
    try:
        char = chr(keycode).lower()
        if char == 'i':
            current_mode = 'IMU'
            finger_imu_enabled = True
            print("\n[模式切换] IMU Control: 主姿态IMU(ID=2) + 食指IMU(ID=1/3) 已启用\n")
        elif char == 'c':
            current_mode = 'CAMERA'
            finger_imu_enabled = False
            print("\n[模式切换] CAMERA Control: 主姿态IMU(ID=2)持续工作，食指IMU(ID=1/3)暂停\n")
    except Exception:
        pass

def unwrap_angle_deg(new_deg: float, prev_unwrapped: float) -> float:
    diff = new_deg - prev_unwrapped
    diff = ((diff + 180.0) % 360.0) - 180.0
    return prev_unwrapped + diff

def normalize_angle_180(deg: float) -> float:
    """将角度归一化到 [-180, 180]，用于显示和四元数转换（避免 365°、-521° 等）"""
    return ((deg + 180.0) % 360.0) - 180.0

GIMBAL_LOCK_PITCH_DEG = 85.0
prev_roll_u = 0.0
prev_pitch_u = 0.0
prev_yaw_u = 0.0
first_attitude = True
last_pos_print_time = 0.0   # 用于周期性打印解算位置
last_linear_acc_print_time = 0.0  # 线性加速度打印节流

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    print("[DexHand2.0] 仿真开始... 请运行 urdf/hand_capture_sender.py（手指 UDP）与 IMU 串口")
    print("【操作提示】在弹出的 MuJoCo 仿真窗口中：")
    print(" ➔ 'i' : IMU ")
    print(" ➔ 'c' : Camera ")

    while viewer.is_running():
        # --- A. 接收 hand_capture_sender 的 UDP 手指数据 --- 
        try:
            data_bytes, addr = sock.recvfrom(1024)
            received_flexions = json.loads(data_bytes.decode())
            alpha = 1
            for i in range(5):
                # 如果当前是 IMU 控制模式，跳过对食指（索引1）的 UDP 覆写
                if i == 1 and current_mode == 'IMU':
                    continue
                current_flexions[i] = (alpha * received_flexions[i]) + ((1 - alpha) * current_flexions[i])
            now_print = time.perf_counter()
            if SHOW_FINGER_STREAM and (now_print - last_finger_print_time >= 0.5):
                print(f"[{current_mode}] thumb:{current_flexions[0]:.2f} index:{current_flexions[1]:.2f} "
                      f"middle:{current_flexions[2]:.2f} ring:{current_flexions[3]:.2f} pinky:{current_flexions[4]:.2f}", end='\r')
                last_finger_print_time = now_print
        except BlockingIOError:
            pass
        except Exception as e:
            pass # 屏蔽无伤大雅的数据错乱输出

        # --- B. 接收多 IMU 串口数据 (自动重包 + 相对位姿解算) ---
        bt_now = time.perf_counter()
        if ser is None or (hasattr(ser, "is_open") and not ser.is_open):
            if bt_now - last_reconnect_try >= IMU_RECONNECT_INTERVAL:
                print("\n[IMU] 串口已断开，正在尝试重连...")
                last_reconnect_try = bt_now
                connect_imu_serial()
        else:
            try:
                n_wait = ser.in_waiting if hasattr(ser, "in_waiting") else 0
                read_n = min(max(n_wait, 1024), 8192) if n_wait > 0 else 1024
                data_bytes = ser.read(read_n)   # 纯二进制读取，不做 decode；突发时自适应增大读长
                if data_bytes:
                    last_imu_rx_time = bt_now
                    bt_bytes_total += len(data_bytes)
                    bt_bytes_window += len(data_bytes)
                    got_wrapped_packet = False
                    saw_wrapped_activity = False
                    for b in data_bytes:
                        imu_id, result = multi_parser.feed(b)
                        if multi_parser.seen_wrapper:
                            saw_wrapped_activity = True
                            multi_parser.seen_wrapper = False
                        if result is not None:
                            got_wrapped_packet = True
                            wrapped_mode_locked = True
                            process_imu_result(imu_id, result)

                    # 兼容旧链路：只有完全没有 0xEE 封包活动时，才回退为 WRIST 原始流
                    if not wrapped_mode_locked and (not got_wrapped_packet) and (not saw_wrapped_activity):
                        for b in data_bytes:
                            fallback_result = decoders[IMU_ID_WRIST].feed(b)
                            if fallback_result is not None:
                                process_imu_result(IMU_ID_WRIST, fallback_result)

                # 已连接但持续无数据：自动触发重连并切换候选端口
                stall_reconnect_seconds = STALL_RECONNECT_SECONDS_USB if IMU_LINK_MODE == 'USB_DEBUG' else STALL_RECONNECT_SECONDS_BT
                stalled_for = bt_now - max(last_imu_rx_time, last_wrist_packet_time)
                if stalled_for >= STALL_WARN_SECONDS and (bt_now - last_data_stall_warn_time) >= 1.0:
                    print(f"\n[IMU] 数据停滞 {stalled_for:.1f}s（端口仍打开），等待自动恢复/重连...")
                    last_data_stall_warn_time = bt_now

                should_reconnect = stalled_for >= stall_reconnect_seconds and (bt_now - last_reconnect_due_stall_time) >= STALL_RECONNECT_COOLDOWN
                if should_reconnect:
                    bt_link_stable = False
                    print(f"\n[IMU] 串口 {active_imu_port} 数据停滞 {stalled_for:.1f}s，执行受控重连...")
                    try:
                        ser.close()
                    except Exception:
                        pass
                    ser = None
                    active_imu_port = None
                    last_reconnect_try = bt_now
                    last_reconnect_due_stall_time = bt_now

            except Exception as e:
                bt_link_stable = False
                active_imu_port = None
                print(f"\n[IMU] 串口异常，正在尝试重连... ({e})")
                try:
                    ser.close()
                except Exception:
                    pass
                ser = None
                last_reconnect_try = bt_now

        # ---------------- IMU 食指角度数学解算 ----------------
        if bt_link_stable and finger_imu_enabled:
            # 计算 IMU2 与 IMU3 的相对旋转: q_rel = conjugate(q2) * q3
            q2_conj = np.array([quat_imu2[0], -quat_imu2[1], -quat_imu2[2], -quat_imu2[3]])
            q_rel = quat_multiply(q2_conj, quat_imu3)
            r_deg, p_deg, y_deg = quat_to_euler(q_rel)
            
            # 假设食指弯曲主要体现在 Pitch 轴 (根据你 IMU 的实际佩戴方向可能需要换成 r_deg 或 y_deg)
            # 假设最大弯曲 90 度映射到 flexion=1.0
            bending_angle = abs(p_deg) 
            target_index_flexion_imu = np.clip(bending_angle / 90.0, 0.0, 1.0)

        # ---------------- 控制权平滑覆写 ----------------
        if finger_imu_enabled:
            # 引入 0.1 的低通滤波，实现视觉到 IMU 的平滑过渡，防止跳变
            alpha_transition = 0.1 
            current_flexions[1] = (alpha_transition * target_index_flexion_imu) + ((1 - alpha_transition) * current_flexions[1])

        # 打印蓝牙吞吐状态
        if bt_now - last_bt_stat_time >= 1.0:
            dt_stat = max(bt_now - last_bt_stat_time, 1e-6)
            rate_kb_s = (bt_bytes_window / 1024.0) / dt_stat
            status_txt = f"稳定({active_imu_port})" if (bt_link_stable and active_imu_port) else "无IMU/重连中"
            print(f"\n【蓝牙接收】模式:{current_mode} | 收到 {bt_bytes_total} 字节 | 速率 {rate_kb_s:.1f} KB/s | WRIST包/s:{wrist_packets_window} | 状态: {status_txt}")
            bt_bytes_window = 0
            wrist_packets_window = 0
            last_bt_stat_time = bt_now

        # --- C. 根位姿写入 mocap（与 move.py 一致：直接驱动，无物理积分）---
        if not first_quat_update:
            prev_quat = data.mocap_quat[mocap_id].copy()
            if np.dot(current_quat, prev_quat) < 0:
                current_quat = -current_quat
                current_quat /= np.linalg.norm(current_quat)
        else:
            first_quat_update = False

        data.mocap_pos[mocap_id] = MOCAP_BASE_POS + current_position * POSITION_SCALE
        data.mocap_quat[mocap_id] = current_quat

        # --- D. 手指驱动（与 move 系列一致：目标角写入 ctrl，并运动学跟随）---
        target_qpos = retarget_human_to_robot(current_flexions)
        for i in range(len(joint_names)):
            adr = joint_qposadr[i]
            data.qpos[adr] = target_qpos[adr]
            data.qvel[joint_dofadr[i]] = 0.0
        for i, act_id in enumerate(actuator_ids):
            data.ctrl[act_id] = target_qpos[joint_qposadr[i]]

        # --- E. 物理步进 ---
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.001)