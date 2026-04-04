# MultiAxisPrinting 项目开发文档

## 1. 文档目的

本文档说明 `MultiAxisPrinting` 仓库当前的开发基线，包括当前版本、模块边界、Qt 应用中 mesh 在 MVP 风格架构下的实现方式、`algorithms` 模块的多线程与解耦策略、lazy load 机制、推荐的 Git 工作流，以及各主要模块的已完成内容和 TODO 状态。

English version:

- `docs/project-development.en.md`

相关模板：

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

文档中用于分支命名示例的 contributor 标识：

- `ltaocg`

## 2. 当前版本信息

- 项目名称：`MultiAxisPrinting`
- 正式版本号：`0.1.0`
- 版本唯一来源：仓库根目录 `VERSION`
- 当前开发分支：`feat/3axis-slicer-direction-mode`
- 当前基线提交：`e1d2f7f`
- 基线提交日期：`2026-03-31`
- 基线提交信息：`feat: update multi-axis slicer project`

建议：

- 后续发布统一以 `VERSION` 作为单一真值源。
- 主窗口标题、About、打包配置和后续 CI/CD 发布步骤都从这个文件读取版本。

## 3. 仓库结构

- `src/main.py`
  Qt 应用入口。
- `src/components`
  主窗口、mesh tree、PyVista viewer、logger、数据管理等 UI 组件。
- `src/algorithms`
  算法插件系统、参数面板、线程封装，以及 slicing、FEA、support、collision、toolpath 等模块。
- `src/utils`
  lazy import、mesh 类型、点选、tet IO、全局路径、版本读取等通用工具。
- `src/test`
  `unittest` 测试模块和回归测试。
- `resources`
  图标、QSS、设置资源。
- `data`
  默认 mesh / project 数据目录。
- `docs`
  开发文档、工作流文档和模板。

## 4. 核心架构

项目本质上是一个基于 `PyQt5 + PyVista + Pydantic` 的桌面算法工作台，核心流程如下：

1. 用户导入 mesh。
2. `DataManager` 调用 mesh IO 工具，把结果写入 `MeshTreeModel`。
3. `MeshTreeView` 负责树结构显示，`MeshPyvistaViewer` 监听 model 信号并更新 3D actor。
4. 用户从 `Algorithm` 菜单打开算法对话框。
5. `AlgorithmWidget` 根据算法定义自动生成参数 UI，并确定输入 mesh、字段、执行模式和线程策略。
6. 算法返回新的 mesh、mesh 集合，或者直接原地修改输入 mesh。
7. 结果重新写回 `MeshTreeModel`，树和 viewer 自动刷新。

当前架构的优点：

- `MeshTreeModel` 是树视图和 3D 视图共享的数据真值源。
- 新算法接入不需要修改 `MainWindow`。
- 基于 Pydantic 的参数模型让算法 UI 定义更紧凑一致。
- 默认线程执行能减少耗时算法对 UI 的阻塞。

## 5. Mesh 在 Qt MVP 模式中的实现

当前实现更准确地说是 Qt MVC 和 MVP 的混合体：

- 用 Qt `QAbstractItemModel` 实现 Model 层
- 用 `QWidget/QTreeView/QtInteractor` 实现 View 层
- 用 `MainWindow`、`DataManager`、`AlgorithmManager`、`AlgorithmWidget` 组成 Presenter / Coordinator 层
- 层之间通过 Qt `signal/slot` 解耦通信

### 5.1 职责划分

#### Model

- `components/meshView/meshTreeModel.py`
  管理 mesh 树结构、可见性、显示模式、当前标量场以及插入/删除通知。
- `components/meshView/meshItem.py`
  表示单个 mesh 节点，保存 `pv_mesh`、actor、mesh 类型、显示状态和字段元数据。
- `utils/meshType.py`
  定义 mesh 类型枚举以及算法输入筛选规则。

#### View

- `components/meshView/meshTreeView.py`
  负责树显示，支持重命名、删除、拖拽、显示模式编辑、活动字段选择。
- `components/meshView/meshPyvistaViewer.py`
  负责 3D actor 构建与刷新、标量渲染、向量 glyph overlay 和几何更新。
- `components/logger/loggerWidget.py`
  负责 GUI 日志显示。
- `components/meshView/pointSelectionDialog.py`
  负责交互式点选和边界条件编辑。

#### Presenter / Coordinator

- `components/mainWindow.py`
  组织 model、view、dock、menu 以及顶层动作。
- `components/dataManager/dataManager.py`
  负责导入导出和项目级协调。
- `algorithms/algorithmManager.py`
  扫描算法目录、生成菜单并打开算法对话框。
- `algorithms/algorithmWidget.py`
  把算法定义转换成可执行的 UI 工作流。

### 5.2 Mesh 执行流

- `DataManager.importMesh()` 通过 mesh IO 工具加载文件。
- `MeshTreeModel.add_mesh()` 把结果包装成 `MeshItem`。
- `MeshTreeView` 自动反映 model 更新。
- `MeshPyvistaViewer` 监听 model 变化并重建或更新对应 actor。
- 算法输出再次写回同一个 model，从而保证 tree 和 viewer 始终同步。

## 6. `algorithms` 模块设计

### 6.1 注册与发现机制

算法系统采用类似插件的目录扫描和基类发现机制：

- `AlgorithmManager` 会递归扫描 `src/algorithms`
- 任何包含 `AlgorithmBase` 子类的 Python 文件都可以被发现
- 菜单层级直接映射目录结构，例如 `slicer`、`fea`、`supportGeneration`、`toolpathGeneration`

### 6.2 多线程机制

算法默认走工作线程执行：

- `AlgorithmBase.executionMode()` 默认返回 `thread`
- `AlgorithmWidget._launch()` 根据 `executionMode()` 选择执行路径
- 在线程模式下，`AlgorithmThreadWrapper(QThread)` 负责实例化算法并调用 `run()`
- 算法通过 `progress_changed` 更新进度
- 包装器通过 `finished(result)` 把结果送回 `AlgorithmWidget`

常见例外：

- 交互式算法，例如 `DefineFEABoundaryConditions`
- 原地编辑类算法，例如 `PlaceOnZPlane`
- 需要主线程 live preview 的算法，例如 `MeshTransformation`

### 6.3 如何与主模块解耦

算法平台和主模块的解耦主要体现在四层：

- `MainWindow` 依赖的是 `AlgorithmManager`，不是具体算法类
- 算法通过稳定的基类和元数据接口暴露能力
- 参数定义走 `Parameters`，运行时输入走 `kwargs`
- 输入筛选发生在 `AlgorithmWidget + MeshTreeModel + MeshItem` 边界

这样新增算法时不需要改顶层窗口接线，分类规模也可以继续扩展。

### 6.4 Lazy Load 机制

lazy load 基础设施在 `utils/lazyImports.py` 中实现，核心包括：

- `_LazyMod`
  延迟加载整个模块。
- `_LazyAttr`
  延迟加载模块中的某个属性。
- `require(globals(), ...)`
  把 lazy proxy 注入到当前模块命名空间。

当前状态：

- 仓库已经具备 lazy load 基础设施
- 许多算法已经在使用
- `supportGeneration.py` 现已把 `tetgen` 和 `scipy.spatial` 改为真正的延迟加载
- 仓库里仍需要继续清理其它重量级顶层导入

## 7. Git 工作流、Contributor 与提交规范

推荐集成路径：

- `feat/* -> dev -> main`

### 7.1 分支角色

- `main`
  只放稳定、可发布的代码。
- `dev`
  共享的日常集成分支。
- `feat/*`
  短生命周期功能分支。
- `fix/*`
  缺陷修复分支。
- `docs/*`
  文档分支。
- `test/*`
  纯测试分支。

### 7.2 分支中必须带 contributor 标识

功能类分支建议带上 contributor 标识，便于多人并行开发时快速识别责任人。

推荐格式：

- `feat/<contributor>/<topic>`
- `fix/<contributor>/<topic>`
- `docs/<contributor>/<topic>`
- `test/<contributor>/<topic>`
- `refactor/<contributor>/<topic>`

contributor 标识规则：

- 优先使用 Git 用户名
- 如果没有用户名，就用 Git 邮箱的 local-part
- 统一使用小写，并在不同分支中保持稳定

当前仓库示例：

- contributor 标识：`ltaocg`
- 分支示例：`feat/ltaocg/version-about-dialog`

说明：

- `dev` 和 `main` 是共享集成分支，不需要在分支名中带 contributor 标识。

### 7.3 推荐日常流程

1. 从 `dev` 拉出 `feat/<contributor>/<topic>`。
2. 在功能分支本地开发并完成测试。
3. 合并到 `dev`。
4. 在 `dev` 上验证集成后的整体行为。
5. 准备发布时，再把 `dev` 合并到 `main`。

### 7.4 约定式提交规范

项目后续建议统一使用 Conventional Commits。

推荐格式：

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

提交示例：

- `feat(slicer): add direction-mode validation`
- `fix(main-window): read version from VERSION file`
- `docs(branching): document feat-dev-main workflow`
- `test(support-generation): cover lazy import behavior`

## 8. 各模块完成情况与 TODO

### 8.1 应用入口与主窗口

已完成：

- Qt 启动流程可用
- `Mesh Tree`、`Mesh Viewer`、`Logger` 三个 dock 已装配
- `Algorithm` 菜单已接上自动算法发现
- `QSettings` 已实现布局保存和恢复
- 主窗口现在可以读取 `VERSION` 并在标题栏 / About 中显示版本

TODO：

- File 菜单多数 action 还没有真正接到业务逻辑
- 缺少项目 dirty-state 管理
- About 之后还可以补环境信息、构建信息

### 8.2 Mesh 视图与模型

已完成：

- 分层 mesh / folder 管理
- 重命名、删除、拖拽到 folder
- 可见性、显示模式、活动标量切换
- viewer 中的标量渲染和向量 glyph overlay
- 几何更新后的 actor 自动重建

TODO：

- 大数据集下 actor 重建性能
- tree 选择和 3D 高亮联动还可加强
- folder / project tree 的持久化

### 8.3 数据管理与文件 IO

已完成：

- mesh 导入导出
- 独立 `.tet` 读写支持
- 根据 cell type / 字段数据推断 mesh 类型

TODO：

- `saveProjectAs()` 和 `openProjectInFolder()` 尚未实现
- project 存取链路还没有闭环
- `Recent Files` 和 `Recent Projects` 尚未实现

### 8.4 日志模块

已完成：

- stdout/stderr 同时重定向到控制台和 GUI logger
- 通过 Qt signal 实现线程安全 GUI 日志
- 按日志等级输出颜色

TODO：

- 文件日志
- 结构化日志元数据
- 更清晰的 logger 分层和命名规范

### 8.5 算法平台核心

已完成：

- 统一算法基类接口
- 自动发现与菜单生成
- 基于 Pydantic 的参数 UI 生成
- 线程执行和主线程执行双路径支持
- 原地 mesh 编辑类算法的 live preview 基础

TODO：

- 更严格的结果契约
- 取消、超时和错误分类
- `AlgorithmWidget` 内部继续拆分

### 8.6 `slicer`

已完成：

- `Slicer`
- `HeatMethodSlicer`
- 带方向模式、喷嘴约束、平滑、校验和较完整测试的 `3AxisSlicer`

TODO：

- `S3Slicer.py` 仍为空
- `HeatMethodSlicer` 仍需更多测试
- slicer 输出命名和元数据仍需统一

### 8.7 `fea`

已完成：

- 交互式边界条件指定
- 边界条件 mask 回写到 mesh
- 简化主应力场求解
- 定向单元测试

TODO：

- 边界条件语义、单位和求解假设需要进一步规范
- 需要补更多材料和载荷场景

### 8.8 `supportGeneration`

已完成：

- 支撑域生成、alpha shape、骨架构建、向量场外推逻辑
- 独立的 support skeleton mesh type
- 通过 lazy load 减少顶层重依赖导入

TODO：

- 需要把原型进一步收敛成稳定模块
- 需要增加单元测试
- 需要明确稳定输入输出契约

### 8.9 `toolpathGeneration`

已完成：

- `ContourToolpathGerneration` 已实现核心 contour-based toolpath 流程

TODO：

- `zigzagToolpathGeneration.py` 仍为空
- 多层结果组织还不完整
- toolpath 格式与测试仍需补足

### 8.10 `collisionDetect`

已完成：

- 基于 `python-fcl` 的碰撞检测原型
- `CollectionDetectLayers` 中逐层喷嘴对齐和碰撞收集逻辑

TODO：

- `CollectionDetectMesh.run()` 尚未完成
- 需要统一输入输出
- 需要测试

### 8.11 工具模块与测试模块

已完成：

- 四面体生成、梯度、变换、glyph、测量等工具算法
- 共用 lazy load 和 mesh 类型工具
- `3AxisSlicer`、`AlgorithmWidget`、`DataManager`、`MeshPyvistaViewer`、`PointSelectionDialog` 已有测试覆盖
- 已补充 `VERSION` 读取与 `supportGeneration` lazy import 的最小回归测试

TODO：

- 工具函数风格和帮助文本还需要统一
- 需要引入 CI
- 需要扩展 `supportGeneration`、`toolpathGeneration`、`collisionDetect` 覆盖率

## 9. 算法开发模板

目前已经提供两份模板，方便后续继续开发算法：

- `docs/templates/algorithm_template.py`
- `docs/templates/test_algorithm_template.py`

建议流程：

1. 复制算法模板到对应算法目录。
2. 修改类名、参数模型、帮助文本和输入类型。
3. 复制测试模板到 `src/test`。
4. 先写最小失败测试，再补实现。

## 10. 总结

当前仓库已经具备一个可扩展桌面算法平台的基本形态，现阶段最成熟的部分主要是：

- Qt 主界面和 mesh 数据模型
- 算法插件框架
- `3AxisSlicer`
- 交互式 FEA 边界条件指定和简化主应力求解
- 一批高价值 GUI / 算法测试

下一阶段最值得持续投入的基础工作仍然是：

- 版本传播统一
- Git 工作流纪律
- project 存取闭环
- 算法契约收口
- 占位模块补全
- 测试和 CI
