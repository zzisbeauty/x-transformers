# """ tests.kvcache_in_zihuigui 的 Docstring ：  观察 KV cache 的工作过程
# """
# import sys  
# from pathlib import Path  
# sys.path.insert(0, str(Path(__file__).parent.parent))  # 添加项目根目录到 Python 路径

# import torch  
# from x_transformers import TransformerWrapper, Decoder  
  
# # 1. 创建一个简单的 decoder-only 模型  
# model = TransformerWrapper(  
#     num_tokens = 256,      # 词汇表大小  
#     max_seq_len = 128,     # 最大序列长度  
#     attn_layers = Decoder(  
#         dim = 20,         # 模型维度(较小便于观察)  
#         depth = 2,         # 层数  
#         heads = 4,         # 注意力头数  
#         attn_flash = False # 关闭 flash attention  
#     )  
# )

# model.eval()  # 设置为评估模式  
  
# # 2. 准备输入  
# prompts = torch.randint(0, 256, (1, 10))  # batch_size=1, seq_len=10  
# print(f"初始 prompts 形状: {prompts.shape}")  

# # 3. 第一次前向传播,获取 cache  
# logits, cache = model(  
#     prompts,  
#     return_intermediates = True  
# )  
# print(f"\nLogits 形状: {logits.shape}")  
# print(f"Cache 类型: {type(cache)}")  
  
# # 4. 查看 cache 内容  
# if hasattr(cache, 'attn_intermediates'):  
#     for i, inter in enumerate(cache.attn_intermediates):  
#         if hasattr(inter, 'cached_kv'):  
#             k, v = inter.cached_kv  
#             print(f"层 {i} - Key 形状: {k.shape}, Value 形状: {v.shape}")  

# # 5. 采样下一个 token  
# next_token = logits[:, -1].argmax(dim=-1, keepdim=True)  
# prompts = torch.cat((prompts, next_token), dim=-1)
# print(f"\n添加新 token 后 prompts 形状: {prompts.shape}")

# # 6. 对比:不使用 cache vs 使用 cache  
# logits_no_cache = model(prompts)
# logits_with_cache = model(prompts, cache=cache)

# print(f"\n不使用 cache 的最后一个 token logits: {logits_no_cache[:, -1, :5]}")  
# print(f"使用 cache 的最后一个 token logits: {logits_with_cache[:, -1, :5]}")  
# print(f"两者是否接近: {torch.allclose(logits_no_cache[:, -1], logits_with_cache[:, -1], atol=1e-6)}")




"""观察 KV cache 的工作过程"""  
import sys    
from pathlib import Path    
sys.path.insert(0, str(Path(__file__).parent.parent))  
  
import torch    
from x_transformers import TransformerWrapper, Decoder    
    
# 1. 创建一个简单的 decoder-only 模型    
model = TransformerWrapper(    
    num_tokens = 256,  
    max_seq_len = 128,  
    attn_layers = Decoder(    
        dim = 64,          # 建议稍大一点,便于观察  
        depth = 2,  
        heads = 4,  
        attn_flash = False # 关闭 flash attention 便于观察  
    )    
)  
  
model.eval()  
    
# 2. 准备输入    
prompts = torch.randint(0, 256, (1, 10))  
print(f"初始 prompts 形状: {prompts.shape}")  

# 3. 第一次前向传播,获取 cache    
logits, cache = model(prompts,  return_intermediates = True)    
print(f"\nLogits 形状: {logits.shape}")  
print(f"Cache 类型: {type(cache)}")  
    
# 4. 查看 cache 内容    
if hasattr(cache, 'attn_intermediates'):    
    print(f"\n缓存了 {len(cache.attn_intermediates)} 层的 attention 中间结果")  
    for i, inter in enumerate(cache.attn_intermediates):    
        if hasattr(inter, 'cached_kv'):    
            k, v = inter.cached_kv    
            print(f"层 {i} - Key 形状: {k.shape}, Value 形状: {v.shape}")  
  
# 5. 采样下一个 token    
next_token = logits[:, -1].argmax(dim=-1, keepdim=True)    
prompts_with_new = torch.cat((prompts, next_token), dim=-1)  
print(f"\n添加新 token 后 prompts 形状: {prompts_with_new.shape}")  
  
# 6. 对比:不使用 cache vs 使用 cache    
print("\n=== 验证 KV-Cache 的正确性 ===")  
logits_no_cache = model(prompts_with_new)  
logits_with_cache = model(prompts_with_new, cache=cache)  
  
print(f"不使用 cache 的最后一个 token logits (前5维): {logits_no_cache[:, -1, :5]}")    
print(f"使用 cache 的最后一个 token logits (前5维): {logits_with_cache[:, -1, :5]}")    
print(f"两者是否完全一致: {torch.allclose(logits_no_cache[:, -1], logits_with_cache[:, -1], atol=1e-6)}")  
  
# 7. 额外:观察性能差异(可选)  
import time  
print("\n=== 性能对比 ===")  
# 不使用 cache  
start = time.time()  
for _ in range(100):  
    _ = model(prompts_with_new)  
no_cache_time = time.time() - start  
  
# 使用 cache    
start = time.time()  
for _ in range(100):  
    _ = model(prompts_with_new, cache=cache)  
with_cache_time = time.time() - start  
  
print(f"不使用 cache: {no_cache_time:.4f}s")  
print(f"使用 cache: {with_cache_time:.4f}s")  
print(f"加速比: {no_cache_time / with_cache_time:.2f}x")