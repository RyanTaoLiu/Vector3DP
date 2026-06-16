# MultiAxisPrinting Development Mind Map / 开发思维导图

Source / 来源: `docs/project-development.en.md`

```mermaid
mindmap
  root((MultiAxisPrinting Development / 开发概览))
    Purpose / 文档目的
      Current development baseline / 当前开发基线
      Module boundaries / 模块边界
      Qt MVP mesh architecture / Qt MVP 风格 Mesh 架构
      Algorithms threading and decoupling / 算法线程与解耦策略
      Lazy loading / 延迟加载
      Git workflow / Git 工作流
      Completed and TODO status / 完成与未完成状态
    Version Baseline / 版本基线
      Project / 项目
        MultiAxisPrinting
      Version / 版本
        0.1.0
      Source of truth / 版本来源
        Root VERSION file / 根目录 VERSION 文件
      Branch / 分支
        dev
      Baseline commit / 基线提交
        635089a
        2026-04-19
        fix align reinforce naming and cell scalar rendering
      Recommendation / 建议
        Use VERSION for title About packaging and CI release / 用 VERSION 统一标题 About 打包和 CI 发布
    Repository Structure / 仓库结构
      src main.py
        Qt application bootstrap / Qt 应用启动入口
      src components
        Main window mesh tree viewer logger data UI / 主窗口 Mesh 树 查看器 日志 数据 UI
      src algorithms
        Plugin system parameters threads slicer FEA support collision toolpath / 插件系统 参数 线程 切片 FEA 支撑 碰撞 路径
      src utils
        Lazy imports mesh typing tet IO paths version loading / 延迟导入 Mesh 类型 tet IO 路径 版本读取
      src test
        unittest and regression tests / 单元测试与回归测试
      resources
        Icons QSS settings / 图标 样式 设置
      data
        Default meshes and projects / 默认 Mesh 与项目数据
      docs
        Development docs workflows templates / 开发文档 工作流 模板
    Core Architecture / 核心架构
      Desktop algorithm workbench / 桌面算法工作台
        PyQt5
        PyVista
        Pydantic
      Main flow / 主流程
        Import mesh / 导入 Mesh
        DataManager loads IO into MeshTreeModel / DataManager 读取并写入 MeshTreeModel
        MeshTreeView and MeshPyvistaViewer render state / 树视图和 3D 查看器渲染状态
        AlgorithmWidget builds parameter UI / AlgorithmWidget 生成参数 UI
        Algorithm returns or mutates mesh / 算法返回或修改 Mesh
        MeshTreeModel refreshes tree and viewer / 模型刷新树与查看器
      Strengths / 当前优势
        Shared source of truth in MeshTreeModel / MeshTreeModel 是统一状态源
        Algorithms added without MainWindow changes / 新算法无需改 MainWindow
        Pydantic keeps parameter UI consistent / Pydantic 保持参数 UI 一致
        Worker threads reduce UI blocking / 工作线程减少界面阻塞
    Mesh MVP Pattern / Mesh MVP 模式
      Model / 模型层
        MeshTreeModel
          Tree structure visibility display mode active scalar / 树结构 可见性 显示模式 当前标量
        MeshItem
          Mesh node actors type display state fields / Mesh 节点 actor 类型 显示状态 字段
        meshType
          Mesh enums and input filtering / Mesh 枚举与输入过滤
      View / 视图层
        MeshTreeView
          Rename delete drag-drop display field selection / 重命名 删除 拖放 显示 字段选择
        MeshPyvistaViewer
          3D actors scalar rendering glyph overlays / 3D actor 标量渲染 glyph 叠加
        LoggerWidget
          GUI logs / 图形日志
        PointSelectionDialog
          Point selection and boundary conditions / 点选择与边界条件
      Presenter Coordinator / 协调层
        MainWindow
          Compose model views docks menus actions / 组装模型 视图 dock 菜单 动作
        DataManager
          Import export project coordination / 导入导出与项目协调
        AlgorithmManager
          Scan directories and create algorithm menus / 扫描目录并生成算法菜单
        AlgorithmWidget
          Translate algorithm definitions into executable UI / 将算法定义转成可执行 UI
      Field Rendering Rules / 字段渲染规则
        p name for point fields / p 表示点字段
        c name for cell fields / c 表示单元字段
        Backward compatible point_based and cell_based / 兼容旧的 point_based 和 cell_based
        Cell rendering uses preference cell / 单元渲染使用 preference cell
        Cell vector overlays use cell centers / 单元向量叠加使用 cell_centers
    Algorithms Module / algorithms 模块
      Discovery / 注册与发现
        AlgorithmManager scans src algorithms / AlgorithmManager 扫描 src algorithms
        Detect AlgorithmBase subclasses / 发现 AlgorithmBase 子类
        Menu mirrors directory structure / 菜单映射目录结构
      Threading / 线程策略
        Default execution mode thread / 默认线程执行
        AlgorithmThreadWrapper runs algorithm / AlgorithmThreadWrapper 执行算法
        progress_changed updates progress bar / progress_changed 更新进度条
        finished returns result to UI / finished 返回结果到 UI
        Exceptions / 例外
          Interactive boundary editing / 交互式边界编辑
          In-place mesh edits / 原地 Mesh 编辑
          Main-thread live preview / 主线程实时预览
      Decoupling / 解耦
        MainWindow depends on AlgorithmManager only / MainWindow 只依赖 AlgorithmManager
        Stable metadata and base-class surface / 稳定元数据和基类接口
        Parameters for schemas kwargs for runtime inputs / Parameters 管 schema kwargs 管运行输入
        Input filtering at widget model item boundary / 输入过滤在 Widget Model Item 边界完成
      Lazy Loading / 延迟加载
        LazyMod for modules / LazyMod 延迟加载模块
        LazyAttr for attributes / LazyAttr 延迟加载属性
        require injects lazy proxies / require 注入延迟代理
        supportGeneration lazy-loads tetgen and scipy spatial / supportGeneration 延迟加载 tetgen 和 scipy spatial
        TODO remove remaining heavy top-level imports / 待清理剩余重型顶层导入
    Git Workflow / Git 工作流
      Integration path / 集成路径
        feat to dev to main
      Branch roles / 分支职责
        main stable release code / main 稳定发布代码
        dev daily integration / dev 日常集成
        feat fix docs test short-lived branches / feat fix docs test 短期分支
      Naming / 命名
        feat contributor topic
        fix contributor topic
        docs contributor topic
        test contributor topic
        refactor contributor topic
      Contributor example / 贡献者示例
        ltaocg
        feat ltaocg version-about-dialog
      Commits / 提交规范
        Conventional Commits
        feat fix docs refactor test chore perf build ci
```

```mermaid
mindmap
  root((Module Status and TODOs / 模块完成度与待办))
    App Bootstrap and Main Window / 应用启动与主窗口
      Completed / 已完成
        Qt startup flow / Qt 启动流程
        Mesh Tree Viewer Logger docks / Mesh 树 查看器 日志 dock
        Algorithm menu discovery / Algorithm 菜单自动发现
        QSettings layout restore / QSettings 恢复布局
        VERSION in title and About entry / 标题与 About 入口读取 VERSION
      TODO / 未完成
        File-menu actions need real logic / File 菜单动作未完全接入
        Project dirty-state handling / 项目脏状态处理
        Expand About with environment and build metadata / About 增加环境与构建信息
    Mesh View and Model / Mesh 视图与模型
      Completed / 已完成
        Hierarchical mesh and folder management / 分层 Mesh 与文件夹管理
        Rename delete drag-drop to folder / 重命名 删除 拖入文件夹
        Visibility display mode active scalar / 可见性 显示模式 当前标量
        Scalar rendering and vector glyph overlays / 标量渲染与向量 glyph
        Actor rebuild after geometry notifications / 几何通知后重建 actor
      TODO / 未完成
        Actor rebuild performance / 大数据 actor 重建性能
        Tree selection to 3D highlighting / 树选择与 3D 高亮联动
        Folder and project tree persistence / 文件夹和项目树持久化
    Data Management and File IO / 数据管理与文件 IO
      Completed / 已完成
        Mesh import export / Mesh 导入导出
        tet read write support / tet 读写支持
        Mesh type inference / Mesh 类型推断
      TODO / 未完成
        saveProjectAs and openProjectInFolder / saveProjectAs 与 openProjectInFolder
        Closed-loop project save load / 项目保存加载闭环
        Recent Files and Recent Projects / 最近文件和最近项目
    Logging / 日志
      Completed / 已完成
        stdout stderr to console and GUI / stdout stderr 输出到控制台与 GUI
        Thread-safe GUI logging / 线程安全 GUI 日志
        Colored output by level / 按级别着色
      TODO / 未完成
        File logging / 文件日志
        Structured metadata / 结构化日志元数据
        Clearer layering and naming / 更清晰的层次与命名
    Algorithm Platform Core / 算法平台核心
      Completed / 已完成
        Unified base interface / 统一算法基类接口
        Discovery and menu generation / 自动发现与菜单生成
        Pydantic parameter UI / Pydantic 参数 UI
        Threaded and main-thread execution / 线程与主线程执行
        Live-preview foundation / 实时预览基础
      TODO / 未完成
        Stricter result contracts / 更严格的结果契约
        Cancellation timeout error categories / 取消 超时 错误分类
        Cleaner AlgorithmWidget separation / AlgorithmWidget 内部职责拆分
    slicer
      Completed / 已完成
        Slicer
        HeatMethodSlicer
        3AxisReinforceSlicer with direction modes constraints smoothing validation tests / 3AxisReinforceSlicer 方向模式 约束 平滑 校验 测试
      TODO / 未完成
        Empty S3Slicer.py / S3Slicer.py 仍为空
        More HeatMethodSlicer tests / 增加 HeatMethodSlicer 测试
        Output naming and metadata standardization / 输出命名和元数据标准化
    fea
      Completed / 已完成
        Boundary-condition assignment / 边界条件交互设置
        Masks written back to meshes / mask 写回 Mesh
        Simplified principal-stress solving / 简化主应力求解
        Targeted unit tests / 定向单元测试
      TODO / 未完成
        Semantics units solver assumptions / 语义 单位 求解器假设
        More material and load cases / 更多材料和载荷工况
    supportGeneration
      Completed / 已完成
        Domain alpha-shape skeleton vector-field extrapolation / 支撑域 alpha-shape 骨架 向量场外推
        Support skeleton mesh type / 支撑骨架 Mesh 类型
        Lazy loading for heavy imports / 重依赖延迟加载
      TODO / 未完成
        Stabilize prototype module / 稳定原型模块
        Unit tests / 单元测试
        Stable input output contract / 稳定输入输出契约
    toolpathGeneration
      Completed / 已完成
        ContourToolpathGerneration core contour flow / ContourToolpathGerneration 核心等高线路径流程
      TODO / 未完成
        Empty zigzagToolpathGeneration.py / zigzagToolpathGeneration.py 仍为空
        Multi-layer result organization / 多层结果组织
        Toolpath formats and tests / 路径格式与测试
    collisionDetect
      Completed / 已完成
        python-fcl prototype / python-fcl 碰撞检测原型
        Per-layer nozzle alignment and collision collection / 分层喷嘴对齐与碰撞集合逻辑
      TODO / 未完成
        CollectionDetectMesh run unfinished / CollectionDetectMesh.run 未完成
        Standardized inputs outputs / 标准化输入输出
        Tests / 测试
    Utilities and Tests / 工具与测试模块
      Completed / 已完成
        Utility algorithms for tet gradients transformations glyphs measurements / tet 梯度 变换 glyph 测量工具算法
        Shared lazy-loading and mesh typing / 共享延迟加载和 Mesh 类型
        Tests for slicer AlgorithmWidget DataManager viewer dialog / slicer AlgorithmWidget DataManager viewer dialog 测试
        Regression tests for VERSION and supportGeneration lazy import / VERSION 与 supportGeneration 延迟导入回归测试
      TODO / 未完成
        Unify helper style and inline help / 统一 helper 风格和内联帮助
        Add CI / 添加 CI
        Expand supportGeneration toolpathGeneration collisionDetect coverage / 扩展支撑 路径 碰撞测试覆盖
    Next Investment / 下一阶段重点
      Version propagation / 版本传播
      Git workflow discipline / Git 工作流纪律
      Project save load / 项目保存加载
      Algorithm contracts / 算法契约
      Placeholder modules / 占位模块
      Testing and CI / 测试与 CI
```
