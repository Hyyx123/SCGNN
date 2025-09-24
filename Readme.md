这里是中科大hyyx大研结题论文的代码仓库

如果您想要修改预测的图，请修改util.py的83行和94行，83行 last_subgraph_count=[counts[10] for counts in subgraph_counts]为所需要预测的图结构，而94行则是作为加强输入嵌入的子结构，input是来源于MLSC的数据集，如果您想要更加详细的数据集，请跳转https://github.com/zxj0302/MLSC，另外，如果您需要加强loss函数，可以对于weighted_l1_loss进行修改，其余的数据过于巨大，所以这里只提供了实验使用的Set_1
