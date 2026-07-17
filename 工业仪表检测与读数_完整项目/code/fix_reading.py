import os; os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import math

def robust_reading(ptr_a, digits):
    """鲁棒读数：自动找刻度弧断点，处理指针超出弧的情况"""
    if len(digits) < 2: return None
    
    # CCW 排序
    ccw = sorted(digits, key=lambda x: x[1])
    n = len(ccw)
    
    # 找最大间隙（刻度弧断点）
    gaps = []
    for i in range(n):
        j = (i+1) % n
        a2 = ccw[j][1]
        if j == 0: a2 += 360
        gaps.append((i, a2 - ccw[i][1]))
    
    bg = max(range(n), key=lambda i: gaps[i][1])
    si = (bg + 1) % n  # 最小值在断点之后
    
    # 展开弧（从最小值开始，单调递增角度）
    uw = []
    for k in range(n):
        idx = (si + k) % n
        v, a = ccw[idx]
        if k == 0:
            uw.append((v, a))
        else:
            prev = uw[-1][1]
            while a < prev: a += 360
            uw.append((v, a))
    
    # 指针展开
    pa = ptr_a
    while pa < uw[0][1]: pa += 360
    while pa > uw[-1][1]: pa -= 360
    
    # 计算平均步长角度
    steps = []
    for i in range(len(uw)-1):
        step_a = uw[i+1][1] - uw[i][1]
        step_v = abs(uw[i+1][0] - uw[i][0])
        if step_v > 0: steps.append(step_a / step_v)
    avg_step = sum(steps) / len(steps) if steps else 10  # avg deg per unit
    
    # 如果指针在弧内: 正常插值
    for i in range(len(uw)-1):
        v1, a1 = uw[i]; v2, a2 = uw[i+1]
        if a1 <= pa <= a2:
            r = (pa - a1) / (a2 - a1) if a2 != a1 else 0
            return v1 + r * (v2 - v1)
    
    # 如果指针在弧外（超过最小值方向）
    if pa > uw[-1][1]:
        v_last, a_last = uw[-1]
        v_prev, a_prev = uw[-2]
        step_dir = v_last - v_prev  # 应该是负的（从高值到低值）
        step_a = a_last - a_prev
        extra_a = pa - a_last
        if abs(step_dir) > 0 and step_a > 0:
            v_per_a = step_dir / step_a
            return v_last + v_per_a * extra_a
    
    # 如果指针在弧外（超过最大值方向）
    if pa < uw[0][1]:
        v_first, a_first = uw[0]
        v_next, a_next = uw[1]
        step_dir = v_next - v_first
        step_a = a_next - a_first
        extra_a = a_first - pa
        if abs(step_dir) > 0 and step_a > 0:
            v_per_a = step_dir / step_a
            return v_first - v_per_a * extra_a
    
    return None

# 测试
digits_list = [
    ([(20,6),(15,59),(10,121),(25,317)], 153, "456.jpg"),
    ([(15,53),(10,115),(5,165),(25,311),(20,360)], 148, "630.jpg"),
    ([(15,51),(10,113),(5,162),(25,309),(20,357)], 148, "693.jpg"),
]
for digs, ptr, name in digits_list:
    r = robust_reading(ptr, digs)
    print(f"{name}: ptr={ptr} -> reading={r:.2f}" if r else f"{name}: N/A")
