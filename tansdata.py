import os
import numpy as np
import warnings
import pickle
import json
from tqdm import tqdm
import torch
import re
import open3d as o3d
import multiprocessing
import warnings
from pointnet2_ops import pointnet2_utils
warnings.filterwarnings("ignore")

def farthest_point_sample(point, npoint):
    """
    Input:
        xyz: pointcloud data, [N, D]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [npoint, D]
    """
    N, D = point.shape
    xyz = point[:,:3]
    centroids = np.zeros((npoint,))
    distance = np.ones((N,)) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(npoint):
        centroids[i] = farthest
        centroid = xyz[farthest, :]
        dist = np.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    point = point[centroids.astype(np.int32)]
    return point

def interpolate_points(point_cloud, target_points=8192):
    n_points = len(point_cloud)

    while n_points < target_points:
        # 计算每个点与其最近邻点的距离
        distances = np.sum((point_cloud[:, np.newaxis] - point_cloud) ** 2, axis=-1)
        np.fill_diagonal(distances, np.inf)  # 避免将点与自身匹配

        # 找到每个点的最近邻点索引
        nearest_indices = np.argmin(distances, axis=1)

        # 对每个点进行插值
        interpolated_points = []
        for i, idx in enumerate(nearest_indices):
            interpolated_points.append((point_cloud[i] + point_cloud[idx]) / 2)

        # 添加插值点到原始点云中
        point_cloud = np.concatenate([point_cloud, np.array(interpolated_points)])

        # 更新点的数量
        n_points = len(point_cloud)

    # 如果点的数量超过目标值，随机选择一些点
    # if n_points > target_points:
    #     indices = np.random.choice(n_points, target_points, replace=False)
    #     point_cloud = point_cloud[indices]

    return point_cloud

# def normalize_point_cloud(point_cloud):
#     """
#     将输入的点云numpy数组归一化
#     :param point_cloud: 输入的点云numpy数组，形状为(N, 3)
#     :return: 归一化后的点云numpy数组
#     """
#     centroid = np.mean(point_cloud, axis=0)
#     point_cloud -= centroid
#     scale = np.max(np.sqrt(np.sum(point_cloud ** 2, axis=1)))
#     point_cloud /= scale
#     return point_cloud

save_path = '/media/kou/Data1/htc/Point-BERT/data/ModelNet/modelnet40_normal_resampled/my_train_8192pts_fps.dat'
cat = json.load(open('/media/kou/Data1/htc/Point-BERT/data/ModelNet/modelnet40_normal_resampled/my_names.json'))
classes = dict(zip(cat, range(len(cat))))


objcets = []
for root, dirs, files in os.walk("/media/kou/Data3/htc/Objects_npy"):
    for file in files:
        objcets.append(file[:-4])
shape_ids = {}
shape_ids['train'] = json.load(
    open("/media/kou/Data1/htc/Point-BERT/data/ModelNet/modelnet40_normal_resampled/my_train.json"))
shape_ids['test'] = json.load(
    open("/media/kou/Data1/htc/Point-BERT/data/ModelNet/modelnet40_normal_resampled/my_test.json"))

split = 'train'
npoints = 8192

shape_names = [re.sub(r"\d+.*", "", x.split('_')[-1]) for x in shape_ids[split]]
datapath = [(shape_names[i], os.path.join('/media/kou/Data1/htc/Point-BERT/data/ModelNet/modelnet40_normal_resampled', "my_data", shape_ids[split][i]) + '.npy') for i
                 in range(len(shape_ids[split]))]

import sharedmem
# 创建共享数组
list_of_points = sharedmem.empty((len(datapath), npoints, 3), dtype=np.float32)
list_of_labels = sharedmem.empty(len(datapath), dtype=np.int32)
# for index in tqdm(range(len(datapath)), total=len(datapath)):
def cal(index):
    global list_of_points, list_of_labels, datapath, classes, npoints
    print(index)
    fn = datapath[index]
    cls = classes[datapath[index][0]]
    cls = np.array([cls]).astype(np.int32)
    point_set = np.load(fn[1]).astype(np.float32)[:,:3]

    if len(point_set) < npoints:
        # 增加点数
        point_pro = interpolate_points(point_set)
        point_pro = farthest_point_sample(point_pro, npoints)
        list_of_points[index, :] = point_pro
    else:
        point_pro = farthest_point_sample(point_set, npoints)
        list_of_points[index, :] = point_pro
    list_of_labels[index] = cls


lock = multiprocessing.Lock()

# 创建线程池，限制最多10个线程
from multiprocessing import Pool
max_processes = 20
pool = Pool(processes=max_processes)

num_jobs = len(datapath)  # 总共要执行的任务数

# 启动进程池
pool.map(cal, range(num_jobs))

# 关闭进程池
pool.close()
pool.join()

# 现在list_of_points和list_of_labels已经被修改
print(list_of_points)
print(list_of_labels)


# 将共享数组或列表转换为普通的numpy数组或列表
points_array = np.array(list(list_of_points))
labels_array = np.array(list(list_of_labels))

with open(save_path, 'wb') as f:
    pickle.dump([points_array, labels_array], f)