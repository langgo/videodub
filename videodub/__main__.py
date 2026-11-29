"""命令行的模块入口。

python -m videodub 与安装后的 videodub 命令都交给 cli.main 处理。
"""

from .cli import main

raise SystemExit(main())
