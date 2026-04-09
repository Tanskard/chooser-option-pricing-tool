# Chooser Option Deployable Pricing Tool

这是一个可部署的 **Chooser Option 双模型定价工具**，采用：

- **BSM Chooser closed-form** 作为基础定价框架
- **Residual RF Screened** 作为机器学习误差修正模型

之所以采用这个结构，是因为前期项目结果表明：BSM 在全样本、分状态与滚动样本外验证下最稳健，而残差修正模型是最合适的机器学习补充方向。

## 目录结构

```text
chooser_pricing_tool/
├── app_streamlit.py          # Streamlit 前端
├── api_fastapi.py            # FastAPI 接口
├── train_residual_model.py   # 用历史 CSV 训练/更新残差模型工件
├── requirements.txt
├── README.md
└── tool/
    ├── data_sources.py
    ├── features.py
    ├── modeling.py
    └── pricing.py
```

## 功能

1. **实时数据接入**
   - 获取 JPM 历史行情
   - 获取 VIX
   - 获取 1Y Treasury rate（FRED）
   - 展示最近可用期权链作为参考

2. **双模型定价**
   - BSM Chooser 价格
   - Residual RF 修正后价格
   - 误差区间（基于验证集残差分位数）

3. **可视化**
   - 价格趋势图
   - Spot × Sigma 参数敏感性热图
   - 模型性能仪表盘

## 运行方式

### 1）安装依赖

```bash
pip install -r requirements.txt
```

### 2）训练本地残差模型（推荐）

使用你项目里的历史训练数据，例如：

```bash
python train_residual_model.py --csv E:\pythonProject2\HUATAI\with_market_prices.csv
```

训练后会在当前目录下生成：

```text
artifacts/
├── residual_rf_screened.joblib
├── features.json
└── metrics.json
```

### 3）启动 Streamlit

```bash
streamlit run app_streamlit.py
```

### 4）启动 FastAPI

```bash
uvicorn api_fastapi:app --reload
```

## 数据要求

训练 CSV 至少应包含：

- `market_price`
- `chooser_bsm_price`
- `close`

如果还包含以下列，工具会自动复用：

- `date`
- `open`, `high`, `low`
- `vix`
- `rf_rate`
- `news_sent_ema7`
- `vol_5`, `vol_20`, `vol_60`
- `return`
- `rv_20`
- `ret_kurt_10`

如果部分列缺失，训练脚本会尽量自动构造简化版特征。

## 说明

- 公开市场通常没有标准化、连续可得的 Chooser Option 真实成交价，因此工具中的“参考期权链”主要用于辅助选择行权价、期限与市场背景。
- 若未训练本地残差模型，工具仍可作为 **BSM 单模型定价器** 使用。
- 若训练了本地残差模型，则会启用 **Residual RF 修正** 与 **误差区间输出**。
