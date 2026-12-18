# Bash Kit 离线安装包

[下载 bash-kit-offline.sh](https://github.com/trebladev/code-snippets/raw/refs/heads/main/package/bash-kit-offline.sh) 后，将文件原样复制到目标机器。使用日常登录用户运行，无需联网或 sudo。请勿用文本编辑器重新保存脚本，末尾包含二进制数据。

```bash
bash bash-kit-offline.sh --check
bash bash-kit-offline.sh
exec bash
```

适用于 Linux x86_64（含 WSL），需要 Bash 5.1–5.x、glibc 2.34+、libgcc_s、可加载内建命令和 Readline 符号。需要 tar、gzip、awk 和常用 GNU 命令行工具。已在 Ubuntu 26.04 WSL 的 Bash 5.3 下断网测试。

安装位置为 `~/.local/share/bash-kit/1.0`。安装器备份已有的 `~/.bashrc` 并追加初始化配置，保留原提示符。若已配置同类插件，请先检查重复加载。

## 组件与快捷键

- 基于 [bash-autosuggest v0.3.1](https://github.com/akazwz/bash-autosuggest/tree/v0.3.1) 的 Rust 定制版提供高亮和行内预测。优先匹配历史，再尝试常用命令的 Bash 补全。按右方向键接受，Alt+F 接受一个词。较慢的补全可能超时。仅加载可信补全脚本，补全函数可以调用外部命令。
- [fzf](https://github.com/junegunn/fzf) 0.67.0 提供 Ctrl+R 历史搜索和 Ctrl+T 文件搜索。
- [zoxide](https://github.com/ajeetdsouza/zoxide) 0.9.8 提供 `z` 目录跳转。
- [bash-completion](https://github.com/scop/bash-completion) 2.16.0 和 Git 补全脚本支持 Tab 补全。

## 校验、导出和卸载

同目录下有 SHA256SUMS 时，运行 `sha256sum -c SHA256SUMS` 检查下载文件。以下命令按需分别执行。

```bash
# 导出 Ubuntu 的 fzf 和 bash-completion 原始 deb
bash bash-kit-offline.sh --extract-debs

# 导出全部文件，包括插件源码和许可证，不修改配置
bash bash-kit-offline.sh --extract

# 卸载后新开 Bash 终端
bash bash-kit-offline.sh --uninstall
```

安装器使用 dpkg-deb 提取文件，缺少该工具时使用内置的预提取副本。卸载后原文件保留在 `~/.local/share/bash-kit/1.0.removed.*`。
