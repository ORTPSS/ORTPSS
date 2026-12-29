# ORTPSS

ORTPSS 是面向涂装缺陷自修复闭环反馈决策的桌面软件项目。当前可用工作流包括 STL 工件导入与位姿编辑，以及根据外部缺陷标注和虚拟相机参数进行网格表面投影。

## 快速开始

需要 Python 3.11 和 Conda。环境定义位于 [`conda/robot_sim_env.yml`](conda/robot_sim_env.yml)：NumPy、SciPy、Pinocchio、Trimesh、HPP-FCL、PySide6、PyVista、PyVistaQt、URDF Parser、NetworkX。VTK 由 PyVista 环境提供，环境文件未单独锁定 VTK 版本。pytest 是测试依赖，不在运行环境定义中。

```powershell
conda env create -f conda/robot_sim_env.yml
conda activate robot_sim
python src/main.py
```

工作台可导入一个或多个 STL。测试场景和固定 ID 数据见[功能回归测试说明](tests/README.md)。

### 更新环境

环境定义变更后，在现有环境中同步依赖：

```powershell
conda env update -n robot_sim -f conda/robot_sim_env.yml
```

## 当前可用流程

- **导入与模型管理：** 从普通工作台导入 STL；模型由服务任务解析、计算 PCA 并写入动态内存，成功后交给视口显示。支持多模型、同名重导入、资源监控和模型释放。当前导入/绘制路径使用导入的完整网格；视口构造失败时会报告错误，不能据此保证任意尺寸网格都能在任意机器上显示。
- **全精度视口交互：** 网格可旋转、缩放和平移；模型选择、包围盒和 PCA 三维球/位姿编辑可在 GUI 中使用。当前源码在导入后直接把原始完整 mesh 转为视口 PolyData，没有简化预览生成路径；若视口构造失败，模型不会自动切换到降面代理。左键单击选模默认关闭，可在左侧「工程资源」树中选中模型；设置 `ORTPSS_RELEASE_PROP_PICKING=1` 后，未拖动的单击释放通过 `vtkOpenGLHardwareSelector` 做单像素 actor/prop 选择。该入口仍需目标机验收，不能把源码路径当作部署机完整验收。历史版本的大网格同步 cell-pick 曾测得按下约 1.76–1.83 秒，测量与代码版本详见[旋转卡顿实测分析](docs/diagnostics/2026-11-18_10stl_not_displayed/旋转卡顿_实测分析.md)；不是当前默认交互实现的性能结论。
- **缺陷标注贴面验证：** 普通工作台可导入合成 `scene.json` 或 `cylinder_scene.json`，选择对应工件后按相机参数将外部点位与轮廓投影到完整网格，并查看命中结果、有效轮廓和失败原因。这是外部标注输入下的网格投影和诊断工作流。样例与字段说明见[贴面测试说明](tests/README.md#缺陷点与轮廓线贴面)及[合成贴面场景](tests/fixtures/surface_projection/scene.json)。

## 尚未形成的产品流程

缺陷数据的生产导入与管理、自动修复判定、修复/喷涂路径规划、机器人运动与碰撞验证、工程保存/加载、产品级导出、真实机器人通信和账号权限尚未形成端到端产品流程；当前菜单或样例数据不覆盖这些工作。服务任务目前支持单次计算及仿真/通信调度接口；实际机器人和外部设备需另行实现与验证。

## 代码入口与架构

- [`src/main.py`](src/main.py)：装配应用上下文与 GUI，是桌面启动入口。
- `src/interaction/gui/`：主窗口、视口、面板与 Qt 工作流。
- `src/interaction/workflows/`：界面会话，例如缺陷投影会话。
- `src/business/`：命令路由与投影请求等业务用例。
- `src/service/`：服务调度、动态内存访问、STL 导入、PCA、位姿变换、投影和其他计算任务。
- `src/core/`：动态/静态内存、数据契约与几何投影约束。
- `src/logging_service/`：日志服务。

这些是源码目录职责的导航，不代表所有依赖都严格只沿单向层级。架构背景见[总体架构说明](OverallArchitecture/OverallArchitecture.md)和[总体架构图](OverallArchitecture/OverallArchitecture.pu)；已整理的代码调用链见[功能描述索引](FunctionDescription/FunctionDescription.md)。

## 测试

在已激活的 `robot_sim` 环境中安装 pytest 并运行完整测试套件：

```powershell
python -m pip install pytest
python -m pytest tests -q
```

指定固定 ID 样例目录：

```powershell
python -m pytest tests -q --fixed-id-dir 'D:\测试数据\工件 A'
```

测试夹具、GUI 桌面要求、定向回归命令及数据目录配置见 [`tests/README.md`](tests/README.md)。部分 GUI 测试需要 Windows 桌面会话和可用 Qt/VTK 渲染环境；离屏测试通过不等于真实窗口渲染或部署机性能验收通过。性能、导入耗时和渲染结论必须连同被测 commit、未提交改动、环境及输入文件 hash 阅读；可参考[10.stl导入显示实测](docs/diagnostics/2026-11-18_10stl_not_displayed/10.stl_导入后不显示_原因实测报告.md)与[旋转卡顿实测分析](docs/diagnostics/2026-11-18_10stl_not_displayed/旋转卡顿_实测分析.md)。

## 项目文档

- [`tests/README.md`](tests/README.md)：用户可运行的回归测试、样例和缺陷投影流程。
- [`OverallArchitecture/OverallArchitecture.md`](OverallArchitecture/OverallArchitecture.md)：既有架构说明；其中尚未同步源码的风险清单应视为历史设计说明。
- [`FunctionDescription/FunctionDescription.md`](FunctionDescription/FunctionDescription.md)：功能调用链文档索引。
- [缺陷点与轮廓线贴面执行计划（初稿）](docs/execution-plan/2026-11-16_缺陷点与轮廓线贴面执行计划_初稿.md)：方案草稿，不代表当前已实现功能。

当前工作区可能含有未提交代码与文档。复现或报告问题时，请同时记录 Git commit、`git status --short`、运行环境、输入数据及配置；仅记录 HEAD 不能唯一确定被测内容。

## 许可证

本项目采用 [GPL-3.0](LICENSE)。