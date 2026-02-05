import mujoco
import mujoco.viewer
import numpy as np
import time

# -----------------------------------------------------------------------------
# 1. 模型加载与参数配置
# -----------------------------------------------------------------------------
try:
    model = mujoco.MjModel.from_xml_path('Hand4.xml')
    # --- 新增功能：设置算法参数 ---
    model.opt.timestep = 8e-5    # 设置步长 (8e-5)
    model.opt.iterations = 1000  # 设置求解器迭代次数
    
    data = mujoco.MjData(model)
except Exception as e:
    print(f"模型加载失败，请检查 XML 文件: {e}")
    raise

# 关节名称列表 (J1:食指, J5:拇指, J2:中指, J3:无名指, J4:小指)
joint_names = [
    'J1', 'J1_1', 'J1_2',   # 食指 (Index)
    'J5', 'J5_1', 'J5_2',   # 拇指 (Thumb)
    'J2', 'J2_1', 'J2_2',   # 中指 (Middle)
    'J3', 'J3_1', 'J3_2',   # 无名指 (Ring)
    'J4', 'J4_1', 'J4_2'    # 小指 (Pinky)
]

actuator_names = [f'motor_{name}' for name in joint_names]
joint_ids = [model.joint(name).id for name in joint_names]
actuator_ids = [model.actuator(name).id for name in actuator_names]

# -----------------------------------------------------------------------------
# 2. 抓握模式映射逻辑
# -----------------------------------------------------------------------------
def get_finger_mask(mode):
    """
    根据不同模式返回手指的激活权重 [Thumb, Index, Middle, Ring, Pinky]
    """
    if mode == "Fist":        # 全手握拳
        return np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    elif mode == "Pinch":     # 二指捏取 (仅拇指和食指)
        return np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    elif mode == "Tripod":    # 三指对捏 (拇指、食指、中指)
        return np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    else:
        return np.array([1.0, 1.0, 1.0, 1.0, 1.0])

def retarget_to_robot(flexion_val, mode="Fist"):
    """
    将单一的弯曲控制值 (0-1) 映射到全身关节，并应用模式掩码
    """
    target_qpos = np.zeros(model.nq)
    mask = get_finger_mask(mode)
    
    # 基础弧度定义
    MAX_FLEX = -1.57
    DISTAL_FLEX = -1.1
    
    # 提取各手指当前的弯曲度
    f_val = flexion_val * mask

    # --- J5: 拇指 (human_idx: 0) ---
    target_qpos[joint_ids[3]] = f_val[0] * 0.45  # 对掌旋转
    target_qpos[joint_ids[4]] = f_val[0] * MAX_FLEX
    target_qpos[joint_ids[5]] = f_val[0] * DISTAL_FLEX
    
    # --- J1: 食指 (human_idx: 1) ---
    target_qpos[joint_ids[0]] = 0.0
    target_qpos[joint_ids[1]] = f_val[1] * MAX_FLEX
    target_qpos[joint_ids[2]] = f_val[1] * DISTAL_FLEX
    
    # --- J2: 中指 (human_idx: 2) ---
    target_qpos[joint_ids[6]] = 0.0
    target_qpos[joint_ids[7]] = f_val[2] * MAX_FLEX
    target_qpos[joint_ids[8]] = f_val[2] * DISTAL_FLEX
    
    # --- J3: 无名指 (human_idx: 3) ---
    target_qpos[joint_ids[9]] = f_val[3] * -0.1
    target_qpos[joint_ids[10]] = f_val[3] * MAX_FLEX
    target_qpos[joint_ids[11]] = f_val[3] * DISTAL_FLEX
    
    # --- J4: 小指 (human_idx: 4) ---
    target_qpos[joint_ids[12]] = f_val[4] * -0.2
    target_qpos[joint_ids[13]] = f_val[4] * MAX_FLEX
    target_qpos[joint_ids[14]] = f_val[4] * DISTAL_FLEX
    
    return target_qpos

# -----------------------------------------------------------------------------
# 3. 主循环与切换逻辑
# -----------------------------------------------------------------------------
modes = ["Fist", "Pinch", "Tripod"]
mode_index = 0
cycle_duration = 4.0  # 每个完整动作（握紧+松开）4秒

with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    
    while viewer.is_running():
        # 计算当前周期内的时间
        elapsed = time.time() - start_time
        
        # 自动切换模式：每 2 个周期切换一次抓握模式
        mode_index = int(elapsed // (cycle_duration * 2)) % len(modes)
        current_mode = modes[mode_index]
        
        # 计算 0 -> 1 -> 0 的平滑正弦信号
        # 使用 sin 函数让动作在顶点处有自然的停顿
        flexion = (np.sin(2 * np.pi * elapsed / cycle_duration - np.pi/2) + 1) / 2
        
        # 获取目标位置
        target_qpos = retarget_to_robot(flexion, mode=current_mode)
        
        # 驱动 Actuators
        for i, act_id in enumerate(actuator_ids):
            data.ctrl[act_id] = target_qpos[joint_ids[i]]
        
        # 物理步进
        mujoco.mj_step(model, data)
        
        viewer.sync()
        # 在控制台实时反馈当前模式
        # print(f"当前模式: {current_mode} | 弯曲度: {flexion:.2f}", end="\r")

        # 匹配物理时间步长
        time.sleep(model.opt.timestep)