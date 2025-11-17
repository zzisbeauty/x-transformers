# 基于你提供的本地 CUDA 镜像
FROM stdcuda:12.4.1

# 设置工作目录
WORKDIR /workspace

# 安装 Python、pip 及依赖
# RUN apt-get update && \
#     apt-get install -y python3 python3-pip git && \
#     pip3 install --upgrade pip

# 安装 x-transformers 相关依赖
# 如果你项目有 requirements.txt，可以在 volume 中挂载后手动安装，或者这里直接安装一些常用依赖
# RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# RUN pip3 install transformers datasets accelerate huggingface_hub modelscope

# 默认启动 bash
CMD ["/bin/bash"]

