
# # 移除十折验证相关函数，直接使用加载时的划分
import networkx as nx
import numpy as np
import torch
import os

class S2VGraph(object):
    def __init__(self, g, label, node_tags=None, node_features=None):
        self.label = label
        self.g = g
        self.node_tags = node_tags
        self.neighbors = []
        self.node_features = node_features  # 初始化为0，后续会被替换
        self.edge_mat = 0
        self.max_neighbor = 0

def load_data(degree_as_tag, only_set1=True):
    """
    确保图的label为[node_num, 1]大小的torch张量，存储最后一项subgraphcounting
    """
    print('从 ./input/Set_1 加载数据...')
    train_graphs = []
    val_graphs = []
    test_graphs = []
    
    label_dict = {}
    feat_dict = {}

    data_dir = "./input"
    set_folders = ["Set_1"] if only_set1 else [
        f for f in os.listdir(data_dir) if f.startswith("Set_") and os.path.isdir(os.path.join(data_dir, f))
    ]
    set_folders.sort(key=lambda x: int(x.split("_")[1]))

    success = False
    for set_folder in set_folders:
        set_path = os.path.join(data_dir, set_folder)
        if not os.path.exists(set_path):
            print(f"错误：{set_path} 不存在")
            continue

        pt_path = os.path.join(set_path, "dataset_compatible.pt")
        if not os.path.exists(pt_path):
            pt_path = os.path.join(set_path, "dataset.pt")
        if not os.path.exists(pt_path):
            print(f"警告：{pt_path} 不存在，跳过")
            continue

        try:
            data = torch.load(pt_path, weights_only=False)
            required_splits = ['train', 'val', 'test']
            if not all(split in data for split in required_splits):
                print(f"警告：{pt_path} 缺少子集键，跳过")
                continue

            for split, graph_list in data.items():
                if split not in required_splits:
                    continue
                if not isinstance(graph_list, list):
                    print(f"警告：{split} 不是列表，跳过")
                    continue

                for idx, graph_data in enumerate(graph_list):
                    if not isinstance(graph_data, dict):
                        print(f"警告：{split} 第 {idx} 个元素不是字典，跳过")
                        continue

                    required_keys = ['x', 'edge_index', 'y']
                    if not all(key in graph_data for key in required_keys):
                        print(f"警告：{split} 第 {idx} 个元素缺少字段 {required_keys}，跳过")
                        continue

                    # 提取子图计数（y的第一行）
                    subgraph_counts = graph_data['y'].cpu().numpy()#这玩意是一个数组，每个数组存的节点的子图计数
                    #每个元素是一个(29)的numpy
                    
                    
                    # 1. 获取节点数量（从x的形状获取）
                    n = graph_data['x'].shape[0]  # node_num
                    
                    # 2. 提取最后一项subgraphcounting作为基础标签值
                    last_subgraph_count=[counts[10] for counts in subgraph_counts]

                    last_subgraph_count = np.array(last_subgraph_count).reshape(-1, 1)
                    last_subgraph_count= torch.tensor(last_subgraph_count, dtype=torch.float32)
                    if (torch.sum(last_subgraph_count)!=0):
                        print("子图计数总和不为0,正常")
                    # 3. 构建[node_num, 1]形状的标签张量
                    # 重复最后一项subgraphcounting到每个节点，形成列向量
                    #graph_label=torch.sum(last_subgraph_count)
                    graph_label=last_subgraph_count
                    # 4. 处理节点特征（除最后一项的子图计数）
                    feature_list=[array[:10] for array in subgraph_counts]
                    node_feats_raw=np.array(feature_list,dtype=np.float32)
                    
                    
                    #if(node_feats_raw.shape[1]!=28):#这里是用来调试是否特征对其的
                    #    print("节点特征维度错误，跳过")
                    if node_feats_raw.shape[0] == n:
                        node_features = torch.tensor(node_feats_raw)
                    else:
                        print("节点特征维度错误，跳过")
                    #if(node_features.shape[1]!=28 ):
                    #    print("节点特征维度错误，跳过,实际维度为{}",format(node_features.shape[1]))

                    # 构建图结构
                    edge_index = graph_data['edge_index']
                    edges = [(edge_index[0, i].item(), edge_index[1, i].item()) 
                             for i in range(edge_index.shape[1])]
                    g = nx.Graph()
                    g.add_nodes_from(range(n))
                    g.add_edges_from(edges)

                    # 节点标签处理
                    node_tags = list(range(n))
                    for tag in node_tags:
                        if tag not in feat_dict:
                            feat_dict[tag] = len(feat_dict)
                    mapped_tags = [feat_dict[tag] for tag in node_tags]

                    # 添加到对应子集
                    s2v_graph = S2VGraph(g, graph_label, mapped_tags, node_features)
                    if split == 'train':
                        train_graphs.append(s2v_graph)
                    elif split == 'val':
                        val_graphs.append(s2v_graph)
                    elif split == 'test':
                        test_graphs.append(s2v_graph)

            success = True
            print(f"成功加载 {set_folder}（train: {len(train_graphs)}, val: {len(val_graphs)}, test: {len(test_graphs)}）")
        except Exception as e:
            print(f"加载 {set_folder} 失败：{str(e)}")
            continue

    # 处理图属性
    all_graphs = train_graphs + val_graphs + test_graphs
    for g in all_graphs:
        # 邻居列表
        g.neighbors = [[] for _ in range(len(g.g))]
        for i, j in g.g.edges():
            g.neighbors[i].append(j)
            g.neighbors[j].append(i)
        # 最大邻居数
        degree_list = [len(neigh) for neigh in g.neighbors]
        g.max_neighbor = max(degree_list) if degree_list else 0
        # 边矩阵
        edges = [list(pair) for pair in g.g.edges()]
        edges.extend([[j, i] for i, j in edges])
        g.edge_mat = torch.LongTensor(edges).transpose(0, 1) if edges else torch.empty((2, 0), dtype=torch.long)
        # 节点特征转为tensor
        g.node_features = torch.FloatTensor(g.node_features)
        
        # 验证标签形状
        

    # 处理度作为标签的情况
    if degree_as_tag:
        for g in all_graphs:
            g.node_tags = list(dict(g.g.degree).values())
            for tag in g.node_tags:
                if tag not in feat_dict:
                    feat_dict[tag] = len(feat_dict)
            g.node_tags = [feat_dict[tag] for tag in g.node_tags]
    
    print(f'# 类别数: {len(label_dict)}')
    print(f'# 训练图数: {len(train_graphs)}')
    print(f'# 验证图数: {len(val_graphs)}')
    print(f'# 测试图数: {len(test_graphs)}')
    
    
    return train_graphs, val_graphs, test_graphs

