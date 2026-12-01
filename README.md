# 纸港修书·慈善修书外援金拨备

从含大量零支出的修书班次估计外请装订工时的拨备金额，按社群站点管理有限补贴。

纸港公益修书站联合会，8 人覆盖 6 个社区志愿修书站。站点接到捐赠修书任务后，活页重缝通常由志愿者完成，只有复杂裂脊或装帧再接需要外请。出纳月底才看到收据，周初仍按站点平摊拨备。

- 大量历史任务没有外请费用，直接拟合 log(金额) 会丢弃这些记录。
- 小额与高负荷任务按同一均值拨备，周末难以挪款。
- 财务需要分站拨备与超额待议条目。

**上游** 各站任务的册数、脊损比、志愿时长和历史外请实付金额。

**下游** 财务得到按站汇总的获拨、待议、无需预留金额及总余额。

## 业务接口

| 模块 | 接口 |
|---|---|
| 站点修书任务册 | `GET /api/datasets` 查询，`POST /api/datasets` 按内容哈希登记 CSV |
| 修书外援拨备测算 | `POST /api/runs` 提交异步计算，`GET /api/runs/{id}` 读取状态、结果和指标 |
| 任务预计外请费用 | `GET /api/domain/station-reserves/{run_id}` 提供下游结构化数据，`GET /api/runs/{id}/csv` 导出明细 |
| 站点拨备与待议表 | `POST /api/runs/{id}/review` 复核签发，`GET /api/runs/{id}/handoff.csv` 导出已签发项目 |
| 周末机动班派班 | `POST /api/dispatch/plan` 按场景求 maximin 最优分班，`POST /api/dispatch/confirm` 两批并发确认，`GET /api/dispatch/ledger` 班次与节省对账 |
| 审计 | `GET /api/audit` 读取导入、计算、签发、退回记录 |

## 周末机动班派班

周末几批修书单共用同一组机动班。引擎位于 `backend/src/business/dispatch/`，与拨备链路相互独立，纯函数 + 显式状态，可离线测算或经接口调用。

- **按站重抽历史（含零元）**：每个站点用本站已有费用记录重抽训练，零元外请记录同样入模。各站拟合同一组三模型——Tweedie GLM、Hurdle-Gamma（零/正二分类 × Gamma）、MLP，结构、超参与随机种子一致，仅训练样本按站不同。
- **整班派给一张单**：一个机动班不可拆分、不可跨站，只能整班派给同站的一张修书单；班次与单均不重叠。
- **志愿时长限于本站历史范围**：派班后志愿时长 = 原时长 + 班次时长，并截断到本站历史 `[min, max]`，越界会标记 `hours_capped`。
- **派班前后费用与节省**：同一组模型分别估派班前、后的外请费，单模型节省 = 派班前 − 派班后（不为负）；以三个模型节省额的**最小值**作为该派班的保守节省额。
- **各站一起分班、maximin**：各站点同时求解班次—单匹配，最大化「各模型估出的最低节省额」之和；小规模式穷举保证全局最优且可复现。
- **两批并发确认**：两批可同时提交，抢到同一班时认**先确认**的一批；输家按剩余班次重算。重算后最低节省额下降则返回 `needs_reconfirmation`，必须显式 `accept_replan` 重新确认；未下降则直接确认。
- **无班可派沿用原排班**：没有可用班次或没有正节省派法时返回空派班（`no_shift_fallback`，节省为 0）。
- **可对账**：确认后 `GET /api/dispatch/ledger` 核对班次唯一归属、各批班次与节省金额，`reconciled=true` 表示占用表与方案完全一致、无重叠。

离线演示（无需数据库）：

```bash
cd backend
python -m src.business.dispatch.demo
```

接口以 `POST /api/dispatch/plan` 提交 `history`（含零元）、`orders`（带 `batch_id`）、`shifts` 与目标 `batch_id`，返回各站模型诊断与该批最优分班；`/api/dispatch/confirm` 与 `/api/dispatch/ledger` 基于进程内演示注册表（带锁）演示两批抢班、重算、重新确认与对账。

## 模型与输入

**复合 Poisson–Gamma Tweedie GLM**

以 power=1.5 的对数链接 Tweedie 回归建模零与正值并存的外请费用。仅用参考任务拟合标准化和回归；留出集计算 deviance 及 MAE，并与恒均值比较。候选金额取整到元，低额由站点统筹。其余按脊损、候估金额及编号稳定排序，同一拨备预算逐单扣减。

| CSV 字段 | 含义 | 格式 |
|---|---|---|
| `sample_id` | 样本编号 | text |
| `split` | 阶段 | 参考 / 留出 / 待处理 |
| `station` | 站点 | 东廊 / 北埠 / 桥南 / 松岭 / 西桥 / 内湾 |
| `books` | 册数 | 1–150 |
| `spine_damage` | 裂脊率 | 0–1 |
| `volunteer_hours` | 可用志愿时长 | 0–60 |
| `cost` | 外请费用（元） | 0–10000 · 可空 |

运行参数 `budget` 默认 1600，范围 100–10000。已拨总额以该上限为准，金额低于 80 元交站点统筹。

数据不足或输入口径不成立时，任务返回 `failed` 及诊断信息。演示使用固定种子；可用数据版本 SHA-256、运行参数与依赖版本复现。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19504/healthz
```

API `http://127.0.0.1:19504`，OpenAPI 入口 `/docs`，数据库端口 `18004`（loopback）。
网关、FastAPI、计算 worker、PostgreSQL 16、Redis 均由 Compose 管理。SQLAlchemy 负责持久化，scikit-learn/NumPy 与 SciPy 用于计算。

默认演示账号的邮箱为 `analyst@demo.local`、`reviewer@demo.local` 和 `viewer@demo.local`，统一密码 `Yangfan-demo-2026`。

| 角色 | 权限 |
|---|---|
| 分析员 `analyst` | 导入 CSV、提交计算、读取结果与导出 |
| 复核员 `reviewer` | 检查业务结果、签发或退回复核 |
| 观察员 `viewer` | 读取数据、计算、交接与审计 |

```bash
curl -fsS http://127.0.0.1:19504/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}'
```

携带返回的 `token`，以 `Authorization: Bearer <token>` 访问业务接口。

## 演示班次

种子数据 `纸港_六站外援拨备_2026-11-29.csv` 的文件可从数据版本接口导出。

1. 08:05 各站上交 260 历史任务、80 留出任务和 8 新任务。
2. 08:20 导入新任务版本，核对零外请记录数。
3. 08:45 财务把本周拨备上限设为 1600 元。
4. 08:50 查看留出偏差与恒均值基线。
5. 09:10 复核高脊损任务先获拨，超额度任务待议。
6. 09:30 签发表交各站外援联络人。

## 维护

- 在容器内重播 seed，执行 `docker compose exec -T backend python -m scripts.seed_demo`。同内容只登记一次。
- 本地开发可安装 `backend/requirements.txt`，进入 `backend/` 后为 API 与 worker 设置相同的数据库和 Redis 连接，再分别运行 `uvicorn src.main:app` 和 `python -m src.worker`。
- `backend/src/business` 存放数据生成、核心算法和业务交接，`models/routes/services` 管理存储、认证、任务和复核，`scripts/seed_demo.py` 与 `migrations` 负责初始化。
- `BACKEND_PORT`、`DB_PORT` 控制本机端口，`SEED_DEMO` 控制启动演示数据，`DB_PASSWORD` 和 `JWT_SECRET` 配置连接与签名。部署时使用独立签名密钥及数据库密码，并关闭演示数据。
- `Role`、`Stage`、`Decision` 位于 `src/constants/workflow.py`，用于 JWT、运行响应和复核接口。
- 派班引擎的纯逻辑与接口测试位于 `backend/tests/`，本地执行 `python -m pytest tests/ -q`（需安装 `requirements.txt` 中的 pytest）。
- 停止本项目用 `docker compose down`，保留数据库与计算产物命名卷。

本项目采用 MIT 许可，详见 LICENSE。
