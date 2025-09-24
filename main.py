import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

from tqdm import tqdm
def split_and_sum(tensor, lengths):
    """
    将张量按长度数组分割并对每段求和
    
    参数:
        tensor: 输入张量，形状为 [l]
        lengths: 正整数数组，元素和为 l
        
    返回:
        新张量，每个元素是对应段的和，形状为 [len(lengths)]
    """
    # 计算累积长度，用于分割
    cumulative = torch.cumsum(torch.tensor([0] + lengths), dim=0)
    # 存储每段的和
    sums = []
    
    # 遍历每个分段
    for i in range(len(lengths)):
        start = cumulative[i]
        end = cumulative[i+1]
        # 分割并求和
        segment = tensor[start:end]
        sums.append(torch.sum(segment))
    
    # 转换为张量返回
    return torch.stack(sums)
from util import load_data
def weighted_l1_loss(y_pred, y_true, non_zero_weight=1.0):#加强非零项的权重
    """
    对非零标签的误差赋予更高权重
    non_zero_weight: 非零项的权重（大于1则强化非零项）
    """
    # 生成掩码：非零项为1，零项为0
    mask = (y_true != 0).float()
    # 非零项权重为non_zero_weight，零项权重为1.0
    weights = mask * (non_zero_weight - 1.0) + 1.0
    # 计算加权L1损失
    L1_loss=weights * torch.abs(y_pred - y_true)
    L2_loss=weights * (y_pred - y_true)**2
    loss = torch.mean(L1_loss)
    return loss
def weighted_l2_loss(y_pred, y_true, non_zero_weight=1.0):#加强非零项的权重
    """
    对非零标签的误差赋予更高权重
    non_zero_weight: 非零项的权重（大于1则强化非零项）
    """
    # 生成掩码：非零项为1，零项为0
    mask = (y_true != 0).float()
    # 非零项权重为non_zero_weight，零项权重为1.0
    weights = mask * (non_zero_weight - 1.0) + 1.0
    # 计算加权L1损失
    L1_loss=weights * torch.abs(y_pred - y_true)
    L2_loss=weights * (y_pred - y_true)**2
    loss = torch.mean(L2_loss)
    return loss

# 替换原损失函数
# criterion = nn.L1Loss()
criterion = weighted_l1_loss
criterion_test=weighted_l1_loss
from models.graphcnn import GraphCNN
def q_error(y_pred, y_true,device,show=False):
    y_up=torch.max(y_pred,y_true).to(device)
    y_down=torch.min(y_pred,y_true).to(device)
    infact=(y_up+1)/(y_down+1)
    infact=torch.abs(infact)#防止出现负数
    q_error=torch.mean(infact)
    return q_error
#criterion = nn.L1Loss()#定义损失函数,使用的为MAEloss

def train(args, model, device, train_graphs, optimizer, epoch,alpha):
    model.train()

    total_iters = args.iters_per_epoch
    pbar = tqdm(range(total_iters), unit='batch')
    q_error_all=0
    loss_accum = 0
    for pos in pbar:
        selected_idx = np.random.permutation(len(train_graphs))[:args.batch_size]

        batch_graph = [train_graphs[idx] for idx in selected_idx]
        output = model(batch_graph)
        label_torch=[graph.label for graph in batch_graph]
        graph_nodes=[graph.node_features.shape[0] for graph in batch_graph]
        labels = torch.cat(label_torch, dim=0).to(device)#这是节点模式
        #labels=split_and_sum(labels, graph_nodes)
        #output=split_and_sum(output, graph_nodes)
        #labels = torch.tensor(label_torch).to(device)#这是图模式的计算
        #compute loss
        loss = criterion(output, labels)#直接对于节点算qerror
        l2_reg= 0 #l2正则化系数
        for parm in model.parameters():
            l2_reg += torch.norm(parm, 2)
        loss=loss+l2_reg*alpha#加入l2正则化
        #backprop
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()         
            optimizer.step()
        
        q_error_all+=q_error(output, labels,device)
        loss = loss.detach().cpu().numpy()
        loss_accum += loss

        #report
        pbar.set_description('epoch: %d' % (epoch))

    average_loss = loss_accum/total_iters
    q_error_train = q_error_all/total_iters
    print("Q error train: %f" % (q_error_train))

    print("CRI training: %f" % (average_loss))

    
    return average_loss#返回平均的loss，也就是训练了若干轮的loss后再进行返回

###pass data to model with minibatch during testing to avoid memory overflow (does not perform backpropagation)
def pass_data_iteratively(model, graphs, minibatch_size = 64):
    model.eval()
    output = []
    idx = np.arange(len(graphs))
    
    for i in range(0, len(graphs), minibatch_size):
        sampled_idx = idx[i:i+minibatch_size]
        if len(sampled_idx) == 0:
            continue
        output.append(model([graphs[j] for j in sampled_idx]).detach())
    return torch.cat(output, 0)#每次算一个minbatch的图，再拼起来

def test(args, model, device, train_graphs, test_graphs, epoch,alpha):
    model.eval()

    output = pass_data_iteratively(model, train_graphs)
    label_torch=[graph.label for graph in train_graphs]
    labels = torch.cat(label_torch, dim=0).to(device)#节点模式
    graph_nodes=[graph.node_features.shape[0] for graph in train_graphs]
    #labels = torch.tensor(label_torch).to(device)#图模式
    output=split_and_sum(output, graph_nodes)
    labels=split_and_sum(labels, graph_nodes)
    acc_train=q_error(output, labels,device,show=True)
    
    mae_train=criterion_test(output,labels)
    cit_train=criterion(output,labels)
    l2_reg=0
    for parm in model.parameters():
            l2_reg += torch.norm(parm, 2)
    mae_train=mae_train+l2_reg*alpha
    mae_train=mae_train/5#有五个点导致重复计数
    output = pass_data_iteratively(model, test_graphs)
    label_torch=[graph.label for graph in test_graphs]
    labels = torch.cat(label_torch, dim=0).to(device)#节点模式
    #labels = torch.tensor(label_torch).to(device)#图模式
    output = pass_data_iteratively(model, test_graphs)
    output=split_and_sum(output, graph_nodes)
    labels=split_and_sum(labels, graph_nodes)
    acc_test=q_error(output, labels,device,show=True)
    graph_nodes=[graph.node_features.shape[0] for graph in test_graphs]
    
    mae_test=criterion_test(output,labels)/5#有五个点导致重复计数
    l2_reg=0
    for parm in model.parameters():
            l2_reg += torch.norm(parm, 2)*0
    mae_test=mae_test+l2_reg
    cit_test=criterion(output,labels)
    print("MAE train: %f test: %f" % (mae_train, mae_test))
    print("cit train: %f test: %f" % (cit_train, cit_test))
    print("q_error train: %f test: %f" % (acc_train, acc_test))

    return acc_train, acc_test

def main():
    # Training settings
    # Note: Hyper-parameters need to be tuned in order to obtain results reported in the paper.
    parser = argparse.ArgumentParser(description='PyTorch graph convolutional neural net for whole-graph classification')
    parser.add_argument('--dataset', type=str, default="MUTAG",
                        help='name of dataset (default: MUTAG)')
    parser.add_argument('--device', type=int, default=2,
                        help='which gpu to use if any (default: 1)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='input batch size for training (default: 32)')
    parser.add_argument('--iters_per_epoch', type=int, default=50,
                        help='number of iterations per each epoch (default: 50)')
    parser.add_argument('--epochs', type=int, default=350,
                        help='number of epochs to train (default: 350)')
    parser.add_argument('--lr', type=float, default=0.0005,
                        help='learning rate (default: 0.01)')#L10.001
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed for splitting the dataset into 10 (default: 0)')
    parser.add_argument('--fold_idx', type=int, default=0,
                        help='the index of fold in 10-fold validation. Should be less then 10.')
    parser.add_argument('--num_layers', type=int, default=3,
                        help='number of layers INCLUDING the input one (default: 5)')
    parser.add_argument('--num_mlp_layers', type=int, default=5,
                        help='number of layers for MLP EXCLUDING the input one (default: 2). 1 means linear model.')
    parser.add_argument('--hidden_dim', type=int, default=128,#32可以跑到1.01的水平
                        help='number of hidden units (default: 64)')
    parser.add_argument('--final_dropout', type=float, default=0.5,
                        help='final layer dropout (default: 0.5)')
    parser.add_argument('--graph_pooling_type', type=str, default="sum", choices=["sum", "average"],
                        help='Pooling for over nodes in a graph: sum or average')
    parser.add_argument('--neighbor_pooling_type', type=str, default="sum", choices=["sum", "average", "max"],
                        help='Pooling for over neighboring nodes: sum, average or max')
    parser.add_argument('--learn_eps', action="store_true",
                                        help='Whether to learn the epsilon weighting for the center nodes. Does not affect training accuracy though.')
    parser.add_argument('--degree_as_tag', action="store_true",
    					help='let the input node features be the degree of nodes (heuristics for unlabeled graph)')
    parser.add_argument('--filename', type = str, default = "",
                                        help='output file')#从而可以利用命令行来调参
    parser.add_argument('--alpha', type = float, default = 0,
                                        help='l2 regularization coefficient')
    parser.add_argument('--output_dim', type = int, default = 12,
                                        help='GNN output dimension')
    args = parser.parse_args()

    #set up seeds and gpu device
    torch.manual_seed(0)
    np.random.seed(0)    
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    graphs = load_data(args.degree_as_tag)#如果数据集有多个，那么就得args.dataset指定哪个数据集

    ##10-fold cross validation. Conduct an experiment on the fold specified by args.fold_idx.
    train_graphs, val_graphs, test_graphs=load_data(args.degree_as_tag)
    # 在 main.py 中，创建模型前添加
    print(f"训练图数量: {len(train_graphs)}")  # 若输出0，说明未加载到数据
    if not train_graphs:
        print("错误：未加载到任何训练图，请检查数据路径和格式")
        return  # 终止程序，避免后续错误
    model = GraphCNN(args.num_layers, args.num_mlp_layers, train_graphs[0].node_features.shape[1],args.hidden_dim, args.output_dim, args.final_dropout, args.learn_eps, args.graph_pooling_type, args.neighbor_pooling_type, device,args.alpha).to(device)#这里的output_dim是常数，本来代表的是labels数，改为回归预测后就变为了outpput的维度

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)


    for epoch in range(1, args.epochs + 1):
        scheduler.step()

        avg_loss = train(args, model, device, train_graphs, optimizer, epoch,args.alpha)
        acc_train, acc_test = test(args, model, device, train_graphs, test_graphs, epoch,args.alpha)

        if not args.filename == "":
            with open(args.filename, 'w') as f:
                f.write("%f %f %f" % (avg_loss, acc_train, acc_test))#前一个是mae，后两个是q_error
                f.write("\n")
        print("")

        print(model.eps)
    

if __name__ == '__main__':
    main()
