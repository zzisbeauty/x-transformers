import torch  
from x_transformers import TransformerWrapper, Decoder  

attn_layers = Decoder(dim = 512,  depth = 12,  heads = 8  )  

# 创建模型 ，做了很多模型维度的封装，比如 输入处理 特殊 Token 处理 输出处理 等
model = TransformerWrapper(  
    num_tokens = 20000,  
    max_seq_len = 1024,  
    attn_layers = attn_layers,
).cuda()  

# 前向传播(不训练)  
x = torch.randint(0, 256, (1, 1024)).cuda()   # torch.Size([1, 1024])。 sequence length,表示序列长度为 1024，x 是输入的 token ID 序列,不是 embedding 向量
with torch.no_grad():
    # 模型内部的数据处理过程很直观，和通常意义上的数据处理过程一致
    # Token Embedding: x (shape: [1, 1024]) 首先通过 token_emb 层转换为 embedding 向量
    #   输入: [batch_size, seq_len] = [1, 1024]
    #   输出: [batch_size, seq_len, dim] = [1, 1024, 512] (假设 dim=512)
    # 位置编码: 然后加上位置编码 pos_emb
    # Attention Layers: 经过多层 attention 和 feedforward 处理,维度保持为 [1, 1024, 512]
    # 输出 Logits: 最后投影到词表大小,输出 shape 为 [1, 1024, 20000] (假设 num_tokens=20000)   
    #   即：output.shape = [1, 1024, vocab_size]
    #   表示模型为输入序列中每个位置的 “下一个 token” 给出的 概率分布（logits）。
    output = model(x)  # (1, 1024, 20000)
