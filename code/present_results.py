import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, FuncFormatter

# 生成模拟数据
x = [50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99]
y_sum = 3264
y1 = [1 - 3231/y_sum, 1 - 3094/y_sum, 1 - 2955/y_sum, 1 - 2787/y_sum, 1 - 2611/y_sum, 1 - 2411/y_sum, 1 - 2251/y_sum, 1 - 2088/y_sum, 1 - 1931/y_sum, 1 - 1743/y_sum, 1 - 1560/y_sum]
y2_sum = 1006+75956
y2 = [1 - 1006/y2_sum, 1 - 558/y2_sum, 1 - 287/y2_sum, 1 - 175/y2_sum, 1 - 123/y2_sum, 1 - 90/y2_sum, 1 - 71/y2_sum, 1 - 62/y2_sum, 1 - 54/y2_sum, 1 - 46/y2_sum, 1 - 37/y2_sum]
y1.reverse()
y2.reverse()
y1 = [i * 100 for i in y1]
y2 = [i * 100 for i in y2]



fig, ax1 = plt.subplots()


ax1.plot(x, y1, 'b-o', label="Noisy Traffic")
ax1.set_xlabel("Threshold of Denoising Models", fontsize=12)
ax1.set_ylabel("Proportion of Retained Traffic (%)", color='black', fontsize=12)
ax1.tick_params(axis='y', labelcolor='b')


# 创建第二个 Y 轴（右侧）
ax2 = ax1.twinx()
ax2.plot(x, y2, 'r-s', label="Valid Traffic")
ax2.tick_params(axis='y', labelcolor='r')
ax2.set_ylim(90, 100.5)



# 添加图例
ax1.legend(loc="upper left", bbox_to_anchor=(0.7, 1.1), frameon=False)
ax2.legend(loc="upper left", bbox_to_anchor=(0.7, 1.16), frameon=False)

plt.show()
plt.savefig("test.png")