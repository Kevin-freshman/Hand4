import mujoco
import mujoco.viewer
import numpy as np
import time

# 加载 MuJoCo 模型（假设 XML 文件名为 'Hand4.xml'，放在当前目录）
model = mujoco.MjModel.from_xml_path('Hand4.xml')
data = mujoco.MjData(model)

# 关节名称列表（根据 XML 中的 joint name）
joint_names = [
    'J1', 'J1_1', 'J1_2',  # 拇指相关
    'J5', 'J5_1', 'J5_2',  # 小指相关
    'J2', 'J2_1', 'J2_2',  # 食指相关
    'J3', 'J3_1', 'J3_2',  # 中指相关
    'J4', 'J4_1', 'J4_2'   # 无名指相关
]

# actuator 名称列表（根据 XML 中的 position name）
actuator_names = [
    'motor_J1', 'motor_J1_1', 'motor_J1_2',
    'motor_J5', 'motor_J5_1', 'motor_J5_2',
    'motor_J2', 'motor_J2_1', 'motor_J2_2',
    'motor_J3', 'motor_J3_1', 'motor_J3_2',
    'motor_J4', 'motor_J4_1', 'motor_J4_2'
]

# 获取关节和 actuator 的 ID
joint_ids = [model.joint(name).id for name in joint_names]
actuator_ids = [model.actuator(name).id for name in actuator_names]

# Retargeting 函数：将人类手部姿势映射到机械手关节
# 假设输入是一个 5 维向量（每个手指的弯曲度，0-1），映射到关节角度
# 这里简单假设：每个手指有 3 个关节，弯曲度线性映射到 [-1.57, 0] rad
def retarget_human_to_robot(human_finger_flexions):
    """
    human_finger_flexions: np.array of shape (5,) for thumb, index, middle, ring, pinky (0: open, 1: closed)
    Returns: target qpos for all joints
    """
    # 目标角度：假设每个手指的关节线性跟随 flexion
    target_qpos = np.zeros(model.nq)
   
    # 拇指 (J1, J1_1, J1_2)
    flexion_thumb = human_finger_flexions[0]
    target_qpos[joint_ids[0]] = flexion_thumb * 1.0   # abduction/adduction
    target_qpos[joint_ids[1]] = flexion_thumb * -1.57  # flexion
    target_qpos[joint_ids[2]] = flexion_thumb * -1.0   # distal flexion
   
    # 小指 (J5, J5_1, J5_2)
    flexion_pinky = human_finger_flexions[4]
    target_qpos[joint_ids[3]] = flexion_pinky * 0.5    # abduction
    target_qpos[joint_ids[4]] = flexion_pinky * -1.57  # flexion
    target_qpos[joint_ids[5]] = flexion_pinky * -1.0   # distal
   
    # 食指 (J2, J2_1, J2_2)
    flexion_index = human_finger_flexions[1]
    target_qpos[joint_ids[6]] = flexion_index * 0.2    # slight abduction
    target_qpos[joint_ids[7]] = flexion_index * -1.57
    target_qpos[joint_ids[8]] = flexion_index * -1.0
   
    # 中指 (J3, J3_1, J3_2)
    flexion_middle = human_finger_flexions[2]
    target_qpos[joint_ids[9]] = 0  # no abduction
    target_qpos[joint_ids[10]] = flexion_middle * -1.57
    target_qpos[joint_ids[11]] = flexion_middle * -1.0
   
    # 无名指 (J4, J4_1, J4_2)
    flexion_ring = human_finger_flexions[3]
    target_qpos[joint_ids[12]] = flexion_ring * -0.2   # slight adduction
    target_qpos[joint_ids[13]] = flexion_ring * -1.57
    target_qpos[joint_ids[14]] = flexion_ring * -1.0
   
    return target_qpos

# 修改后的输入函数：模拟抓握动作（所有手指同步从0到1弯曲，然后释放）
def simulate_grasping_input(t, cycle_duration=5.0):
    """
    Simulate a grasping motion:
    - Over cycle_duration seconds: 0 to cycle_duration/2: flexion from 0 (open) to 1 (closed/grasp)
    - cycle_duration/2 to cycle_duration: flexion from 1 back to 0 (release)
    Returns: [thumb, index, middle, ring, pinky] flexion (0-1), all fingers synchronized for grasping
    """
    phase = (t % cycle_duration) / cycle_duration  # Normalized phase [0, 1]
    if phase < 0.5:
        flexion = phase * 2.0  # Increase from 0 to 1
    else:
        flexion = (1.0 - (phase - 0.5) * 2.0)  # Decrease from 1 to 0
    
    # All fingers use the same flexion for synchronized grasping
    return np.full(5, flexion)  # [flexion] * 5 for all fingers

# 主循环：使用 viewer 渲染，并应用 retargeting
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    while viewer.is_running():
        t = (time.time() - start_time)/10
       
        # 获取模拟抓握输入
        human_flexions = simulate_grasping_input(t)
       
        # retarget 到 target qpos
        target_qpos = retarget_human_to_robot(human_flexions)
       
        # 设置 ctrl（因为是 position actuator，ctrl 就是目标位置）
        for i, act_id in enumerate(actuator_ids):
            data.ctrl[act_id] = target_qpos[joint_ids[i]]
       
        # 模拟一步
        mujoco.mj_step(model, data)
       
        # 同步 viewer
        viewer.sync()
       
        time.sleep(0.01)  # 控制循环速度