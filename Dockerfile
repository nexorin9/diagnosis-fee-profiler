# 诊断费用画像比对器 - Dockerfile

FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 安装项目
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# 复制项目源码
COPY src/ ./src/
COPY data/ ./data/
COPY benchmark/ ./benchmark/
COPY static/ ./static/

# 创建输出目录
RUN mkdir -p output

# 设置环境变量
ENV PYTHONUNBUFFERED=1

# 默认命令
CMD ["python", "-m", "src", "--help"]

# 暴露端口（用于API服务）
EXPOSE 8000

# 标签
LABEL maintainer="diagnosis-fee-profiler"
LABEL description="按DRG/DIP主诊断分组，对比同诊断下不同科室/医生的检查检验费用"