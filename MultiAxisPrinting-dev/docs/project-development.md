# MultiAxisPrinting 开发说明

## 1. 目的

本文档记录 `MultiAxisPrinting` 仓库当前的开发基线，包括当前版本、模块边界、Qt MVP 风格下的 mesh 实现方式、`algorithms` 模块的线程与解耦策略、lazy-loading 机制、推荐的 Git 工作流，以及主要模块的完成度与 TODO。

English version:

- `docs/project-development.en.md`

相关模板：

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

分支命名示例里使用的贡献者标识：

- `ltaocg`

## 2. 当前版本信息

- 项目名：`MultiAxisPrinting`
- 正式版本：`0.1.0`
- 版本唯一来源：仓库根目录 `VERSION`
- 当前共享开发分支：`dev`
- 当前基线提交：`635089a`
- 基线提交日期：`2026-04-19`
- 基线提交说明：`fix: align reinforce naming and cell scalar rendering`

建议：

- 将 `VERSION` 作为 release 版本号的唯一来源。
- 主窗口标题、About 对话框、打包元数据和后续 CI/CD 发布步骤都应从运行时读取版本号。

## 3. 仓库结构

- `src/main.py`
  Qt 应用入口。
- `src/components`
  主窗口、mesh tree、PyVista viewer、logger 和数据管理等 UI 组件。
- `src/algorithms`
  算法插件系统、参数面板、线程封装，以及 slicing、FEA、support、collision、toolpath 等模块。
- `src/utils`
  lazy import、mesh 类型、点选、tet IO、全局路径、版本读取等共享工具。
- `src/test`
  基于 `unittest` 的测试模块和针对性的回归测试。
- `resources`
  图标、QSS 和设置资源。
- `data`
  默认 mesh 和 project 目录。
- `docs`
  开发文档、流程文档和模板。

## 4. 核心架构

项目本质上是一个基于 `PyQt5 + PyVista + Pydantic` 的桌面算法工作台，核心流程如下：

1. 用户导入 mesh。
2. `DataManager` 调用 mesh IO 工具，把结果写入 `MeshTreeModel`。
3. `MeshTreeView` 负责树结构显示，`MeshPyvistaViewer` 监听 model 信号并更新 3D actor。
4. 用户从 `Algorithm` 菜单打开算法对话框。
5. `AlgorithmWidget` 根据算法定义自动生成参数 UI，并确定输入 mesh、字段、执行模式和线程策略。
6. 算法返回一个 mesh、mesh 集合，或直接原地修改输入 mesh。
7. 结果重新写回 `MeshTreeModel`，从而保证 tree 和 viewer 始终同步。

当前优点：

- `MeshTreeModel` 同时作为 tree 和 3D view 的共享状态源。
- 新算法可以在不修改 `MainWindow` 的情况下接入。
- 基于 Pydantic 的参数模型让算法 UI 紧凑且一致。
- 工作线程执行减少了长耗时算法对 UI 的阻塞。

## 5. Qt MVP 模式下的 Mesh 机制

项目可以理解为 Qt MVC + MVP 的混合结构：

- 基于 Qt `QAbstractItemModel` 的 Model 层
- `QWidget/QTreeView/QtInteractor` 组成的 View 层
- 以 `MainWindow`、`DataManager`、`AlgorithmManager`、`AlgorithmWidget` 为核心的 Presenter / Coordinator 层
- 使用 Qt `signal/slot` 在这些层之间通信

### 5.1 职责映射

#### Model

- `components/meshView/meshTreeModel.py`
  负责 mesh 树结构、可见性、显示模式、当前活动字段以及插入/删除通知。
- `components/meshView/meshItem.py`
  表示一个 mesh 节点，保存 `pv_mesh`、actor、mesh 类型、显示状态和字段元数据。
- `utils/meshType.py`
  定义 mesh 类型枚举和算法输入过滤规则。

#### View

- `components/meshView/meshTreeView.py`
  负责树显示，支持重命名、删除、拖拽、显示模式编辑和活动字段选择。
- `components/meshView/meshPyvistaViewer.py`
  负责 3D actor 构建与刷新、标量渲染、向量 glyph overlay 和几何更新。
- `components/logger/loggerWidget.py`
  负责 GUI 日志显示。
- `components/meshView/pointSelectionDialog.py`
  负责交互式点选择和边界条件编辑。

#### Presenter / Coordinator

- `components/mainWindow.py`
  组合 model、view、dock、menu 和顶层动作。
- `components/dataManager/dataManager.py`
  负责导入导出和 project 级协调。
- `algorithms/algorithmManager.py`
  扫描算法目录、创建菜单项并打开算法对话框。
- `algorithms/algorithmWidget.py`
  把算法定义转换为可执行的 UI 流程。

### 5.2 Mesh 执行流

- `DataManager.importMesh()` 通过 mesh IO 工具读取文件。
- `MeshTreeModel.add_mesh()` 把结果包装成 `MeshItem`。
- `MeshTreeView` 自动反映 model 更新。
- `MeshPyvistaViewer` 监听 model 变化并重建或更新对应 actor。
- 算法输出再次写回同一个 model，从而保证 tree 和 viewer 同步。

### 5.3 字段引用与 Viewer 渲染约定

- `MeshItem` 用前缀字段引用区分 point/cell 数据：
  `p:<name>` 表示 point field，`c:<name>` 表示 cell field。
- 为兼容旧数据和旧 UI 状态，仍然接受
  `point_based:<name>` 和 `cell_based:<name>`。
- `MeshPyvistaViewer` 会先解析字段引用，再决定使用 point-data 还是 cell-data 渲染。
- 在较新的 PyVista 版本中，cell 标量渲染需要使用 `preference="cell"`，不再使用旧的 `use_cell_scalars=True` 参数。
- cell 向量字段的 glyph overlay 仍然通过 `cell_centers()` 转成点后再生成箭头显示。

## 6. `algorithms` 模块设计

### 6.1 注册与发现

算法系统采用插件式设计，通过目录扫描和基类检测实现自动发现：

- `AlgorithmManager` 递归扫描 `src/algorithms`
- 任意包含 `AlgorithmBase` 子类的 Python 文件都可以被发现
- 菜单层级与目录结构保持一致，例如 `slicer`、`fea`、`supportGeneration`、`toolpathGeneration`

### 6.2 线程策略

算法默认在工作线程中执行：

- `AlgorithmBase.executionMode()` 默认返回 `thread`
- `AlgorithmWidget._launch()` 根据 `executionMode()` 选择执行路径
- 在线程模式下，`AlgorithmThreadWrapper(QThread)` 实例化算法并调用 `run()`
- 算法通过 `progress_changed` 更新进度条
- 包装器通过 `finished(result)` 把结果返回给 `AlgorithmWidget`

典型例外：

- 交互式算法，例如 `DefineFEABoundaryConditions`
- 原地修改 mesh 的算法，例如 `PlaceOnZPlane`
- 需要主线程 live preview 的算法，例如 `MeshTransformation`

### 6.3 与主模块的解耦

算法平台主要通过四种方式和主模块解耦：

- `MainWindow` 依赖 `AlgorithmManager`，不依赖具体算法实现
- 算法通过稳定的元数据接口和基类接口暴露行为
- 参数 schema 通过 `Parameters` 传递，运行时输入通过 `kwargs` 传递
- 输入过滤发生在 `AlgorithmWidget + MeshTreeModel + MeshItem` 的边界上

这样可以在不修改顶层窗口的前提下扩展算法类别，也让新算法具备更好的独立性。

### 6.4 Lazy Loading

lazy loading 通过 `utils/lazyImports.py` 实现，核心包括：

- `_LazyMod`
  延迟加载整个模块。
- `_LazyAttr`
  延迟加载模块中的特定属性。
- `require(globals(), ...)`
  将 lazy proxy 注入模块命名空间。

当前状态：

- lazy-load 基础设施已经存在
- 很多算法已经在使用
- `supportGeneration.py` 已对 `tetgen`、`scipy.spatial` 等重依赖做了延迟导入
- 仓库里仍然需要继续清理剩余的重型顶层 import

## 7. Git 工作流、贡献者与提交规范

推荐集成路径：

- `feat/* -> dev -> main`

### 7.1 分支角色

- `main`
  仅放稳定、可发布代码。
- `dev`
  共享日常集成分支。
- `feat/*`
  短生命周期功能分支。
- `fix/*`
  短生命周期修复分支。
- `docs/*`
  文档分支。
- `test/*`
  仅测试分支。

### 7.2 分支名中的贡献者标识

功能类分支建议包含贡献者标识，方便并行开发时跟踪责任归属。

推荐格式：

- `feat/<contributor>/<topic>`
- `fix/<contributor>/<topic>`
- `docs/<contributor>/<topic>`
- `test/<contributor>/<topic>`
- `refactor/<contributor>/<topic>`

贡献者标识规则：

- 优先使用 Git 用户名
- 如果没有 Git 用户名，使用配置邮箱的 local-part
- 保持小写，并在不同分支中保持一致

当前仓库示例：

- 贡献者标识：`ltaocg`
- 示例分支：`feat/ltaocg/version-about-dialog`

说明：

- `dev` 和 `main` 是共享集成分支，不需要在名字里加入贡献者标识。

### 7.3 日常推荐流程

1. 从 `dev` 拉出 `feat/<contributor>/<topic>`。
2. 在功能分支上实现并本地测试。
3. 合并回 `dev`。
4. 在 `dev` 上验证集成行为。
5. 准备发布时再从 `dev` 合并到 `main`。

### 7.4 Conventional Commits 要求

项目建议所有新提交都使用 Conventional Commits 风格。

格式要求：

- `<type>(<scope>): <summary>`

推荐类型：

- `feat`
- `fix`
- `docs`
- `refactor`
- `test`
- `chore`
- `perf`
- `build`
- `ci`

示例：

- `feat(slicer): add direction-mode validation`
- `fix(main-window): read version from VERSION file`
- `docs(branching): document feat-dev-main workflow`
- `test(support-generation): cover lazy import behavior`

## 8. 模块状态与 TODO

### 8.1 应用启动与主窗口

已完成：

- Qt 启动流程可用
- `Mesh Tree`、`Mesh Viewer` 和 `Logger` dock 已组装
- 自动算法发现已接入 `Algorithm` 菜单
- `QSettings` 可以保存和恢复布局状态
- 主窗口可以读取 `VERSION` 并在标题/About 入口显示

TODO：

- File 菜单里多数动作仍未接入真实逻辑
- project dirty-state 处理尚未完成
- About 内容后续可以补充环境/构建元数据

### 8.2 Mesh 视图与 Model

已完成：

- 分层 mesh/folder 管理
- 重命名、删除、拖拽进 folder
- 可见性、显示模式、活动标量切换
- viewer 中的标量渲染和向量 glyph overlay
- 几何通知后的 actor 自动重建
- `p:` / `c:` 前缀字段引用
- 对 `point_based:` / `cell_based:` 旧前缀的兼容
- 基于 `preference="cell"` 的新 PyVista cell 标量渲染兼容

TODO：

- 大数据集上的 actor 重建性能
- 树选择与 3D 高亮之间更强的联动
- folder 和 project tree 的持久化

### 8.3 数据管理与文件 IO

已完成：

- mesh 导入导出
- 专用 `.tet` 读写支持
- 基于 cell type 或 field data 的 mesh 类型推断

TODO：

- `saveProjectAs()` 和 `openProjectInFolder()` 尚未实现
- project 保存/加载还没形成闭环
- `Recent Files` 和 `Recent Projects` 尚未实现

### 8.4 日志

已完成：

- stdout/stderr 同时重定向到控制台和 GUI logger
- 通过 Qt signal 的线程安全 GUI 日志
- 按级别着色的日志输出

TODO：

- 文件日志
- 结构化日志元数据
- 更清晰的 logger 分层和命名规范

### 8.5 算法平台核心

已完成：

- 统一的算法基类接口
- 自动发现和菜单生成
- 基于 Pydantic 的参数 UI 生成
- 线程执行和主线程执行支持
- 原地 mesh 编辑的 live-preview 基础

TODO：

- 更严格的结果契约
- 取消、超时和错误分类
- `AlgorithmWidget` 内部更清晰的职责划分

### 8.6 `slicer`

已完成：

- `Slicer`
- `HeatMethodSlicer`
- `3AxisReinforceSlicer`，包含方向模式、喷嘴约束、平滑、校验和较完整测试

TODO：

- `S3Slicer.py` 仍为空
- `HeatMethodSlicer` 还需要更多测试
- slicer 输出命名和元数据仍需进一步标准化

### 8.7 `fea`

已完成：

- 交互式边界条件指定
- 边界条件 mask 写回 mesh
- 简化主应力求解
- 针对性单元测试

TODO：

- 边界条件语义、单位和求解假设的正式化
- 更多材料参数和载荷工况

### 8.8 `supportGeneration`

已完成：

- support 域生成、alpha shape、骨架构建和向量场外推
- 专用 support skeleton mesh type
- 通过 lazy loading 降低顶层重依赖

TODO：

- 将原型进一步收敛为稳定模块
- 增加单元测试
- 明确稳定的输入/输出契约

### 8.9 `toolpathGeneration`

已完成：

- `ContourToolpathGerneration` 实现了核心 contour-based toolpath 流程

TODO：

- `zigzagToolpathGeneration.py` 仍为空
- 多层结果组织还不完整
- toolpath 格式和测试仍需完善

### 8.10 `collisionDetect`

已完成：

- 基于 `python-fcl` 的碰撞检测原型
- `CollectionDetectLayers` 中的逐层喷嘴对齐与碰撞收集逻辑

TODO：

- `CollectionDetectMesh.run()` 尚未完成
- 输入/输出标准化
- 测试

### 8.11 工具模块与测试

已完成：

- 四面体生成、梯度、变换、glyph 和测量等工具算法
- 共享 lazy loading 和 mesh typing 工具
- `3AxisReinforceSlicer`、`AlgorithmWidget`、`DataManager`、`MeshPyvistaViewer`、`PointSelectionDialog` 的测试覆盖
- `VERSION` 读取和 `supportGeneration` lazy import 的最小回归测试

TODO：

- 统一 helper 风格和内联帮助说明
- 增加 CI
- 扩展 `supportGeneration`、`toolpathGeneration` 和 `collisionDetect` 的覆盖率

## 9. 模板

未来新增算法时可参考两份模板：

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

推荐流程：

1. 把算法模板复制到正确的算法类别目录。
2. 重命名类、参数模型、help 文本和输入类型。
3. 把测试模板复制到 `src/test`。
4. 先写最小失败测试，再实现算法。

## 10. 总结

仓库已经具备一个可扩展桌面算法平台的基本形态。当前最成熟的部分包括：

- Qt 主界面与 mesh 数据模型
- 算法插件框架
- `3AxisReinforceSlicer`
- 交互式 FEA 边界条件指定与简化主应力求解
- 针对性的 GUI / 算法测试

下一阶段最值得投入的仍然是基础能力稳定化：

- 版本传播
- Git 工作流纪律
- project 保存/加载
- 算法契约
- 占位模块补全
- 测试与 CI
