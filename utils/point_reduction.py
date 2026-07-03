import os
import numpy as np
from scipy.interpolate import interp1d


def read_2d_array_from_txt(line_path):
    with open(line_path, 'r', encoding = "utf8") as f:
        points = np.array(
            list(
                map(
                    lambda x: list(
                        map(
                            lambda y: float(y),
                            x.split()
                        )
                    ),
                    f.readlines()
                )
            )
        )
    return points


def resample_3d_curve(curve, num_points):
    t = np.linspace(0, 1, len(curve))
    t_new = np.linspace(0, 1, num_points)
    
    resampled_curve = np.zeros((num_points, 3))
    for i in range(3):
        f = interp1d(t, curve[:,i], kind = 'cubic')
        resampled_curve[:,i] = f(t_new)
    
    return resampled_curve

# 转换后的数据存放路径
transform_path = './transform_data_LF/'
# 是否存在transform_path,不存在则创建
# load_strip_line 301
# mould_line 301
# original_strip_line 301
# pred_results 301


# path = 'transform_data_LF/'

# fidelities = ['LF/']
if not os.path.exists(transform_path):
    print('transform_path not exists')    
    # data_path = 'data/'
    # # data_list = os.listdir(data_path)
data_list = [
    'load_strip_line/',
    'mould_line/',
    'original_strip_line/',
    # 'pred_results/',
    # 'stretch_bending_params/',
    # 'strip_section_tiff/',
    'unload_strip_line/',
    # 'cost_time/'
]

types = ['type_0/', 'type_1/', 'type_2/', 'type_3/', 'type_4/']

for dir in data_list:
    my_path = transform_path + dir
    for t in types:
        my_path_t = my_path + t
        if not os.path.exists(my_path_t):
            continue
        # 循环该文件夹下所有txt文件
        for file in os.listdir(my_path_t):
            if file.endswith('.txt'):
                point = read_2d_array_from_txt(my_path_t + file)
                resampled_curve = resample_3d_curve(point, 301)
                with open(my_path_t + file, 'w') as f:
                    for i in range(301):
                        f.write(f"{resampled_curve[i][0]:.4f} {resampled_curve[i][1]:.4f} {resampled_curve[i][2]:.4f}\n")
                        # f.write(str(resampled_curve[i, 0]) + ' ' + str(resampled_curve[i, 1]) + ' ' + str(resampled_curve[i, 2]) + '\n')
                        print(my_path_t + file, 'done!')
            # print(point)
            # break



