import mujoco
import mujoco.viewer
import numpy as np
import time

# -----------------------------------------------------------------------------
# 1. 模型加载与初始化
# -----------------------------------------------------------------------------
# 加载 MuJoCo 模型（假设 XML 文件名为 'Hand4.xml'）

try:
    model = mujoco.MjModel.from_xml_path('Hand4.xml')
    # --- 新增功能：设置算法参数 ---
    model.opt.timestep = 8e-5    # 设置步长 (8e-5)
    model.opt.iterations = 1000  # 设置求解器迭代次数
    
    data = mujoco.MjData(model)
except Exception as e:
    print(f"模型加载失败，请检查 XML 文件: {e}")
    raise
# 关节名称列表（完全遵循你提供的顺序和定义）
joint_names = [
    'J1', 'J1_1', 'J1_2',   # 食指 (Index)
    'J5', 'J5_1', 'J5_2',   # 拇指 (Thumb)
    'J2', 'J2_1', 'J2_2',   # 中指 (Middle)
    'J3', 'J3_1', 'J3_2',   # 无名指 (Ring)
    'J4', 'J4_1', 'J4_2'    # 小指 (Pinky)
]

# actuator 名称列表（假设前缀为 motor_）
actuator_names = [f'motor_{name}' for name in joint_names]

# 获取 ID
joint_ids = [model.joint(name).id for name in joint_names]
actuator_ids = [model.actuator(name).id for name in actuator_names]

# -----------------------------------------------------------------------------
# 2. 运动学重定向 (Retargeting)
# -----------------------------------------------------------------------------
def retarget_human_to_robot(human_finger_flexions):
    """
    human_finger_flexions: np.array [Thumb, Index, Middle, Ring, Pinky] (0:张开, 1:闭合)
    """
    target_qpos = np.zeros(model.nq)
    
    # 定义标准弯曲弧度 (通常握拳时 MCP/PIP 关节在 -1.5 到 -1.6 弧度左右)
    MAX_FLEX = -1.57
    DISTAL_FLEX = -1.1
    
    # --- 1. 拇指 (J5系列) -> 对应 human_finger_flexions[0] ---
    flex_thumb = human_finger_flexions[0]
    # J5: 对掌/旋转。抓握时拇指需要向掌心靠拢
    target_qpos[joint_ids[3]] = flex_thumb * 0.4  
    # J5_1, J5_2: 拇指弯曲
    target_qpos[joint_ids[4]] = flex_thumb * MAX_FLEX
    target_qpos[joint_ids[5]] = flex_thumb * DISTAL_FLEX
    
    # --- 2. 食指 (J1系列) -> 对应 human_finger_flexions[1] ---
    flex_index = human_finger_flexions[1]
    target_qpos[joint_ids[0]] = 0.0  # 食指侧向摆动通常保持中立
    target_qpos[joint_ids[1]] = flex_index * MAX_FLEX
    target_qpos[joint_ids[2]] = flex_index * DISTAL_FLEX
    
    # --- 3. 中指 (J2系列) -> 对应 human_finger_flexions[2] ---
    flex_mid = human_finger_flexions[2]
    target_qpos[joint_ids[6]] = 0.0
    target_qpos[joint_ids[7]] = flex_mid * MAX_FLEX
    target_qpos[joint_ids[8]] = flex_mid * DISTAL_FLEX
    
    # --- 4. 无名指 (J3系列) -> 对应 human_finger_flexions[3] ---
    flex_ring = human_finger_flexions[3]
    # 轻微向心收拢 (Adduction)
    target_qpos[joint_ids[9]] = flex_ring * -0.1
    target_qpos[joint_ids[10]] = flex_ring * MAX_FLEX
    target_qpos[joint_ids[11]] = flex_ring * DISTAL_FLEX
    
    # --- 5. 小指 (J4系列) -> 对应 human_finger_flexions[4] ---
    flex_pinky = human_finger_flexions[4]
    # 较明显的向心收拢，模拟手掌“杯状”结构
    target_qpos[joint_ids[12]] = flex_pinky * -0.2
    target_qpos[joint_ids[13]] = flex_pinky * MAX_FLEX
    target_qpos[joint_ids[14]] = flex_pinky * DISTAL_FLEX
    
    return target_qpos

# -----------------------------------------------------------------------------
# 3. 抓握输入生成
# -----------------------------------------------------------------------------
def simulate_grasping_input(t, cycle_duration=2.0):
    """
    生成平滑的抓握周期信号。
    """
    phase = (t % cycle_duration) / cycle_duration
    # 使用 smoothstep 使动作在两端更平缓，更像真实手部动作
    x = phase * 2.0 if phase < 0.5 else (1.0 - (phase - 0.5) * 2.0)
    flexion = x * x * (3 - 2 * x) 
    
    # 返回同步的 5 指信号 [Thumb, Index, Middle, Ring, Pinky]
    return np.full(5, flexion)

# -----------------------------------------------------------------------------
# 4. 主循环
# -----------------------------------------------------------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    
    # 设置模拟频率
    while viewer.is_running():
        # 实时时间
        t = (time.time() - start_time)/10
        
        # 1. 获取抓握输入信号 (0-1)
        human_flexions = simulate_grasping_input(t)
        
        # 2. 映射到机械手目标位置
        target_qpos = retarget_human_to_robot(human_flexions)
        
        # 3. 驱动执行器
        # 因为我们已经把 joint_ids 的顺序和 target_qpos 的计算逻辑对应好了
        for i, act_id in enumerate(actuator_ids):
            # 将对应关节的目标值赋给对应的 actuator
            data.ctrl[act_id] = target_qpos[joint_ids[i]]
        
        # 4. 物理步进
        mujoco.mj_step(model, data)
        
        # 5. 同步渲染器
        viewer.sync()
        
        # 稍微休眠以匹配物理步长，避免占用过多 CPU
        time.sleep(model.opt.timestep)