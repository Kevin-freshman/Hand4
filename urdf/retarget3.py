import mujoco
import mujoco.viewer
import numpy as np
import time

# -----------------------------------------------------------------------------
# 1. 模型加载与初始化
# -----------------------------------------------------------------------------
# 加载 MuJoCo 模型（假设 XML 文件名为 'Hand4.xml'，放在当前目录）
try:
    model = mujoco.MjModel.from_xml_path('Hand4.xml')
except ValueError:
    print("错误: 未找到 'Hand4.xml'。请确保文件在当前目录下。")
    # 为了演示代码逻辑，如果没有文件，这里会报错退出。
    # 实际运行时请确保 xml 文件存在。
    raise

data = mujoco.MjData(model)

# 关节名称列表（保持原有顺序：拇指 -> 小指 -> 食指 -> 中指 -> 无名指）

joint_names = [
    'J1', 'J1_1', 'J1_2',  # 食指 (Index)
    'J5', 'J5_1', 'J5_2',  # 拇指 (Thumb)
    'J2', 'J2_1', 'J2_2',  # 中指 (Middle)
    'J3', 'J3_1', 'J3_2',  # 无名指 (Ring)
    'J4', 'J4_1', 'J4_2'   # 小指 (Pinky)
]
# Actuator 名称列表（对应关节）
actuator_names = [
    'motor_J1', 'motor_J1_1', 'motor_J1_2',
    'motor_J5', 'motor_J5_1', 'motor_J5_2',
    'motor_J2', 'motor_J2_1', 'motor_J2_2',
    'motor_J3', 'motor_J3_1', 'motor_J3_2',
    'motor_J4', 'motor_J4_1', 'motor_J4_2'
]

# 获取关节和 actuator 的 ID
# 注意：如果有任何名称在 xml 中不存在，这行代码会报错
joint_ids = [model.joint(name).id for name in joint_names]
actuator_ids = [model.actuator(name).id for name in actuator_names]

# -----------------------------------------------------------------------------
# 2. 运动学映射 (Retargeting)
# -----------------------------------------------------------------------------
def retarget_human_to_robot(human_finger_flexions):
    """
    将人类手部弯曲度 (0.0 张开 ~ 1.0 握拳) 映射到机械手关节角度。
    
    human_finger_flexions: np.array (5,) -> [拇指, 食指, 中指, 无名指, 小指]
    """
    # 初始化目标角度数组
    target_qpos = np.zeros(model.nq)
    
    # 定义最大弯曲角度 (弧度)，通常 -1.57 (90度) 到 -1.8 左右是握拳
    max_flex = -1.6 
    max_distal_flex = -1.2
    
    # --- 1. 拇指 (Thumb) - 对应索引 0 (J1) ---
    # 拇指需要特殊的对掌运动 (Opposition)
    flexion_thumb = human_finger_flexions[0]
    # J1: 外展/对掌。为了抓握，拇指通常需要旋转向掌心。
    # 假设正向是外展，为了抓握可能需要调整到特定角度或保持稍微内收。
    target_qpos[joint_ids[0]] = 0.2 + (flexion_thumb * 0.3) 
    # J1_1: 掌指关节弯曲
    target_qpos[joint_ids[1]] = flexion_thumb * max_flex
    # J1_2: 指间关节弯曲
    target_qpos[joint_ids[2]] = flexion_thumb * max_distal_flex
    
    # --- 2. 食指 (Index) - 对应索引 1 (human) -> 映射到列表索引 6,7,8 (J2) ---
    flexion_index = human_finger_flexions[1]
    target_qpos[joint_ids[6]] = 0.0  # 食指通常直指
    target_qpos[joint_ids[7]] = flexion_index * max_flex
    target_qpos[joint_ids[8]] = flexion_index * max_distal_flex
    
    # --- 3. 中指 (Middle) - 对应索引 2 (human) -> 映射到列表索引 9,10,11 (J3) ---
    flexion_middle = human_finger_flexions[2]
    target_qpos[joint_ids[9]] = 0.0
    target_qpos[joint_ids[10]] = flexion_middle * max_flex
    target_qpos[joint_ids[11]] = flexion_middle * max_distal_flex
    
    # --- 4. 无名指 (Ring) - 对应索引 3 (human) -> 映射到列表索引 12,13,14 (J4) ---
    flexion_ring = human_finger_flexions[3]
    # 抓握时，无名指稍微向中指靠拢 (Adduction) 有助于包裹物体
    target_qpos[joint_ids[12]] = flexion_ring * -0.1 
    target_qpos[joint_ids[13]] = flexion_ring * max_flex
    target_qpos[joint_ids[14]] = flexion_ring * max_distal_flex

    # --- 5. 小指 (Pinky) - 对应索引 4 (human) -> 映射到列表索引 3,4,5 (J5) ---
    flexion_pinky = human_finger_flexions[4]
    # 抓握时，小指会有更明显的内收
    target_qpos[joint_ids[3]] = flexion_pinky * -0.2
    target_qpos[joint_ids[4]] = flexion_pinky * max_flex
    target_qpos[joint_ids[5]] = flexion_pinky * max_distal_flex
    
    return target_qpos

# -----------------------------------------------------------------------------
# 3. 输入信号生成
# -----------------------------------------------------------------------------
def simulate_grasping_input(t, cycle_duration=4.0):
    """
    模拟抓握信号生成器。
    周期性生成 0 -> 1 -> 0 的信号。
    """
    # 归一化时间相位 [0, 1]
    phase = (t % cycle_duration) / cycle_duration
    
    if phase < 0.5:
        # 前半段：0 -> 1 (抓紧)
        # 使用 smoothstep 函数让动作更像生物，而不是生硬的线性
        p = phase * 2.0
        flexion = p * p * (3 - 2 * p) 
    else:
        # 后半段：1 -> 0 (松开)
        p = (phase - 0.5) * 2.0
        p = 1.0 - p
        flexion = p * p * (3 - 2 * p)
    
    # 五个手指同步动作
    return np.full(5, flexion)

# -----------------------------------------------------------------------------
# 4. 主循环
# -----------------------------------------------------------------------------
print("启动 MuJoCo 查看器...")
print("按 ESC 退出。")

with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    
    while viewer.is_running():
        # 获取当前时间（不除以10，保持正常时间流速，动作更自然
        # kz:实际效果不佳 还是得除
        current_time = (time.time() - start_time)/5
        
        # 1. 获取模拟输入 (5个手指的弯曲度 0.0-1.0)
        human_flexions = simulate_grasping_input(current_time)
        
        # 2. 计算目标关节角度 (Retargeting)
        target_qpos = retarget_human_to_robot(human_flexions)
        
        # 3. 将目标角度发送给 Actuator (PID控制)
        # 这里的关键是 actuator_ids 的顺序必须与 joint_ids 在 retarget 中使用的顺序对应
        # 基于 actuator_names 和 joint_names 的定义顺序一致，这里直接映射是安全的
        for i, act_id in enumerate(actuator_ids):
            # target_qpos 索引通过 joint_ids[i] 获取
            data.ctrl[act_id] = target_qpos[joint_ids[i]]
        
        # 4. 物理步进
        mujoco.mj_step(model, data)
        
        # 5. 更新画面
        viewer.sync()
        
        # 控制循环频率，防止跑得太快导致视觉卡顿，同时接近实时模拟
        time.sleep(model.opt.timestep)