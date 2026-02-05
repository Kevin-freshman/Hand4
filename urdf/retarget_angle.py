import mujoco
import mujoco.viewer
import numpy as np
import time

# -----------------------------------------------------------------------------
# 1. 模型加载与参数配置
# -----------------------------------------------------------------------------
try:
    model = mujoco.MjModel.from_xml_path('Hand5.xml')
    # 设置高精度仿真参数
    model.opt.timestep = 5e-5    # 步长
    model.opt.iterations = 1000  # 迭代次数
    data = mujoco.MjData(model)
except Exception as e:
    print(f"模型加载失败: {e}")
    raise

# 关节名称列表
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
# 2. 改进的运动学重定向 (带分段锁定逻辑)
# -----------------------------------------------------------------------------
def retarget_human_to_robot(human_finger_flexions, distal_threshold=0.35):
    """
    human_finger_flexions: np.array [Thumb, Index, Middle, Ring, Pinky] (0-1)
    distal_threshold: 远端关节激活阈值。在手指弯曲到该比例前，指尖保持伸直。
    """
    target_qpos = np.zeros(model.nq)
    
    # 基础弧度定义
    MAX_FLEX = -1.57    # 近端/中间关节最大弯曲
    DISTAL_MAX = -1.1   # 远端关节最大弯曲
    
    # 定义手指映射逻辑（为了代码整洁，定义一个内部处理函数）
    def get_staggered_flexion(f_val):
        # 近端关节直接随 flexion 变化
        proximal = f_val * MAX_FLEX
        # 远端关节逻辑：低于阈值时强制为 0，高于阈值后快速赶上
        if f_val < distal_threshold:
            distal = 0.0
        else:
            # 将 [threshold, 1.0] 映射到 [0.0, 1.0]
            remap_val = (f_val - distal_threshold) / (1.0 - distal_threshold)
            distal = remap_val * DISTAL_MAX
        return proximal, distal

    # --- 1. 食指 (J1系列) ---
    p, d = get_staggered_flexion(human_finger_flexions[1])
    target_qpos[joint_ids[0]] = 0.0 # 中立
    target_qpos[joint_ids[1]] = p
    target_qpos[joint_ids[2]] = d*-1
    
    # --- 2. 拇指 (J5系列) ---
    # 拇指通常需要更早激活远端以形成捏取，这里单独处理或调低阈值
    f_t = human_finger_flexions[0]
    target_qpos[joint_ids[3]] = f_t * 0.45 # 对掌旋转
    target_qpos[joint_ids[4]] = f_t * MAX_FLEX
    target_qpos[joint_ids[5]] = f_t * DISTAL_MAX # 拇指通常不设延迟，防止错过接触
    
    # --- 3. 中指 (J2系列) ---
    p, d = get_staggered_flexion(human_finger_flexions[2])
    target_qpos[joint_ids[6]] = 0.0
    target_qpos[joint_ids[7]] = p
    target_qpos[joint_ids[8]] = d*(-1)
    
    # --- 4. 无名指 (J3系列) ---
    p, d = get_staggered_flexion(human_finger_flexions[3])
    target_qpos[joint_ids[9]] = f_t * -0.1 # 轻微内收
    target_qpos[joint_ids[10]] = p
    target_qpos[joint_ids[11]] = d*(-1)
    
    # --- 5. 小指 (J4系列) ---
    p, d = get_staggered_flexion(human_finger_flexions[4])
    target_qpos[joint_ids[12]] = f_t * -0.2 # 明显内收
    target_qpos[joint_ids[13]] = p
    target_qpos[joint_ids[14]] = d*(-1)
    
    return target_qpos

# -----------------------------------------------------------------------------
# 3. 平滑输入生成
# -----------------------------------------------------------------------------
def simulate_grasping_input(t, cycle_duration=3.0):
    phase = (t % cycle_duration) / cycle_duration
    # Smoothstep 曲线
    x = phase * 2.0 if phase < 0.5 else (1.0 - (phase - 0.5) * 2.0)
    flexion = x * x * (3 - 2 * x) 
    return np.full(5, flexion)

# -----------------------------------------------------------------------------
# 4. 主循环
# -----------------------------------------------------------------------------
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    
    while viewer.is_running():
        # 实时时间轴
        real_t = time.time() - start_time
        
        # 1. 获取输入
        human_flexions = simulate_grasping_input(real_t)
        
        # 2. 映射目标（增加 threshold 参数控制指尖锁定）
        target_qpos = retarget_human_to_robot(human_flexions, distal_threshold=0.4)
        
        # 3. 驱动控制
        for i, act_id in enumerate(actuator_ids):
            data.ctrl[act_id] = target_qpos[joint_ids[i]]
        
        # 4. 物理步进
        mujoco.mj_step(model, data)
        
        # 5. 同步渲染
        viewer.sync()
        
        # 频率控制
        time.sleep(model.opt.timestep)