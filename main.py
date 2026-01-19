"""
周刊语义化搜索

Claude Opus 4.5 生成代码+人工微调
"""
import os
import glob
import hashlib
import json
import pickle
import re
import typing as t
from pathlib import Path

import faiss

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from sentence_transformers import SentenceTransformer


class MarkdownChunker:
    @staticmethod
    def _extract_title(content: str) -> str:
        """提取文章标题（一级标题）"""
        match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_second_title(content: str) -> str:
        """提取文章标题（二级标题）"""
        match = re.search(r"^##\s+(.+)$", content, re.MULTILINE)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _extract_no_title(content: str) -> t.Tuple[str, str]:
        """提取子项标题（可能是链接格式 [标题](url) 或纯文本）"""
        content = content.strip()
        if content.isnumeric():
            return content, ""
        first_line = content.splitlines()[0]
        items = first_line.split("、", 1)
        if len(items) == 1:
            items = first_line.split(".", 1)
        no = items[0].strip()
        title = ""
        if len(items) > 1:
            title = re.sub(r"\[([^]]+)]\([^)]+\)", r"\1", items[1].strip())
        return no, title

    @staticmethod
    def _chunk_predict(
        content: str, predict: t.Callable[[str], bool]
    ) -> t.Tuple[str, t.List[str]]:
        lines = content.strip().splitlines(keepends=True)
        chunks = []
        buf = []
        leading = content
        has_predict = False
        for line in lines:
            if predict(line):
                if has_predict:
                    chunks.append("".join(buf).strip())
                else:
                    leading = "".join(buf).strip()
                buf = []
                has_predict = True
            buf.append(line)
        if buf and has_predict:
            chunks.append("".join(buf))
        return leading, list(filter(lambda x: len(x) > 0, chunks))

    @classmethod
    def _chunk_prefix(cls, content: str, prefix: str) -> t.Tuple[str, t.List[str]]:
        return cls._chunk_predict(content, lambda line: line.startswith(prefix))

    @classmethod
    def chunk_weekly(cls, content: str) -> list[dict]:
        """
        针对周刊格式的智能分块：
        - 按二级标题分割大块
        - 二级标题下的编号项（1、2、3... ）单独成块
        - 保留上下文信息（标题、章节）
        """

        def is_no_item(line: str) -> bool:
            """判断是否编号项（1. 1、...）"""
            line = line.strip()
            ns = line.split("、", 1)
            if len(ns) == 1:
                ns = line.split(".", 1)
            if len(ns) > 1:
                return ns[0].isnumeric()
            return line.isnumeric()

        chunks = []

        # 提取文章标题
        article_title = cls._extract_title(content)

        # 按二级标题分块
        _, sections = cls._chunk_prefix(content, "## ")
        for section in sections:
            section_title = cls._extract_second_title(section)
            if section_title in ("历史上的本周", "订阅", "往年回顾", "欢迎订阅"):
                continue
            second_text, items = cls._chunk_predict(section, is_no_item)
            if second_text and not second_text.endswith(
                section_title
            ):  # 除了标题之外还有内容
                # 挂在二级标题下面的内容
                chunks.append(
                    {
                        "text": cls.clean_markdown_text(second_text),
                        "article_title": article_title,
                        "section": section_title,
                        "item_title": "",
                        "item_num": "",
                    }
                )

            for item in items:
                # 提取子项标题（可能是链接格式 [标题](url) 或纯文本）
                item_num, item_title = cls._extract_no_title(item)
                chunks.append(
                    {
                        "text": cls.clean_markdown_text(item),
                        "article_title": article_title,
                        "section": section_title,
                        "item_title": item_title.strip(),
                        "item_num": item_num,
                    }
                )

        return chunks

    @staticmethod
    def clean_markdown_text(md_text: str) -> str:
        """
        清洗 Markdown 文本，提取干净的纯文本用于语义搜索。

        处理内容：
        - 移除代码块（```...``` 和 `...`）
        - 移除图片 ![...](...)
        - 将链接 [text](url) 转为 text
        - 移除 HTML 标签（如 <div>, <!-- comment -->）
        - 移除 YAML front matter（如 ---\ntitle: ...\n---）
        - 合并多行空白，规范化段落间距
        - 保留标题、列表、引用等结构的语义（转为空格或句号）
        """
        if not isinstance(md_text, str):
            return ""

        text = md_text.strip()

        # 1. 移除 YAML front matter (常见于博客/笔记)
        text = re.sub(
            r"^---\s*\n.*?\n---\s*\n", "", text, flags=re.DOTALL | re.MULTILINE
        )

        # 2. 移除代码块：```code``` 和 `inline code`
        text = re.sub(r"```[\s\S]*?```", " ", text)  # 多行代码块
        text = re.sub(r"`[^`\n]+`", " ", text)  # 行内代码

        # 3. 移除图片：![alt](src)
        text = re.sub(r"!\[.*?\]\(.*?\)", " ", text)

        # 4. 提取链接文本：[显示文字](url) → 显示文字
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

        # 5. 移除多余 Markdown 符号（但保留语义分隔）
        # 将标题、列表、引用等转换为自然分隔
        text = re.sub(
            r"^#{1,6}\s*", "。", text, flags=re.MULTILINE
        )  # # 标题 → 句号开头
        text = re.sub(r"^[-*+]\s+", " ", text, flags=re.MULTILINE)  # 列表项
        text = re.sub(r"^>\s+", " ", text, flags=re.MULTILINE)  # 引用块

        # 6. 清理空白和特殊字符
        text = re.sub(r"\s+", " ", text)  # 合并所有空白字符
        text = re.sub(r"[ \t\r\n]+", " ", text)  # 统一空格
        text = text.strip()

        return text


class MarkdownSemanticSearch:
    def __init__(self, docs_dir: str, db_dir: str = "./faiss_db"):
        self.docs_dir = docs_dir
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(exist_ok=True)

        # 中文友好的多语言模型
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.dimension = 384

        # 文件路径
        self.index_path = self.db_dir / "faiss. index"
        self.docs_path = self.db_dir / "documents.pkl"
        self.cache_path = self.db_dir / "index_cache.json"

        self._load_index()

    def _load_index(self):
        if self.index_path.exists() and self.docs_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.docs_path, "rb") as f:
                self.documents = pickle.load(f)
            self.cache = (
                json.loads(self.cache_path.read_text())
                if self.cache_path.exists()
                else {}
            )
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.documents = []  # [(filepath, chunk_text, metadata), ...]
            self.cache = {}

    def _save_index(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.docs_path, "wb") as f:
            pickle.dump(self.documents, f)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False))

    def _get_file_hash(self, filepath: str) -> str:
        content = Path(filepath).read_bytes()
        return hashlib.md5(content).hexdigest()

    def _extract_title(self, content: str) -> str:
        """提取文章标题（一级标题）"""
        match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        return match.group(1).strip() if match else ""

    def _chunk_weekly_markdown(self, content: str, filepath: str) -> list[dict]:
        return MarkdownChunker.chunk_weekly(content)

    def index_documents(self, force_rebuild: bool = False):
        """索引文档"""
        md_files = glob.glob(f"{self.docs_dir}/issue-*.md", recursive=True)

        needs_rebuild = force_rebuild
        for filepath in md_files:
            file_hash = self._get_file_hash(filepath)
            if self.cache.get(filepath) != file_hash:
                needs_rebuild = True
                self.cache[filepath] = file_hash

        if not needs_rebuild:
            print(f"索引已是最新，共 {len(md_files)} 篇文档")
            return

        print(f"正在索引 {len(md_files)} 篇文档...")

        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents = []
        all_texts = []

        for filepath in md_files:
            content = Path(filepath).read_text(encoding="utf-8")
            chunks = self._chunk_weekly_markdown(content, filepath)

            for chunk in chunks:
                # 构建用于向量化的文本（包含上下文）
                search_text = (
                    f"{chunk['section']} {chunk['item_title']} {chunk['text']}"
                )
                all_texts.append(search_text)

                # 存储完整信息
                self.documents.append(
                    {
                        "filepath": str(Path(filepath)),
                        "article_title": chunk["article_title"],
                        "section": chunk["section"],
                        "item_title": chunk["item_title"],
                        "text": chunk["text"],
                    }
                )

        if all_texts:
            embeddings = self.model.encode(all_texts, show_progress_bar=True)
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)

        self._save_index()
        print(f"索引完成：{len(md_files)} 篇文档，{len(all_texts)} 个文本块")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """语义搜索"""
        if self.index.ntotal == 0:
            return []

        query_vec = self.model.encode([query])
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k * 2)

        results = []
        seen = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            doc = self.documents[idx]

            # 去重：相同文章+章节+子项 只保留一个
            key = (doc["filepath"], doc["section"], doc["item_title"])
            if key in seen:
                continue
            seen.add(key)

            # 构建显示文本
            snippet = (
                doc["text"][:400] + "..." if len(doc["text"]) > 400 else doc["text"]
            )

            results.append(
                {
                    "file": doc["filepath"],
                    "article": doc["article_title"],
                    "section": doc["section"],
                    "item": doc["item_title"],
                    "snippet": snippet,
                    "score": float(score),
                }
            )

            if len(results) >= top_k:
                break

        return results


def format_results(results: list[dict]) -> str:
    """格式化搜索结果"""
    if not results:
        return "未找到相关内容"

    output = []
    for i, r in enumerate(results, 1):
        output.append(f"\n{'=' * 70}")
        output.append(f"📰 [{i}] {r['article']}")
        output.append(
            f"📂 章节: {r['section']}" + (f" > {r['item']}" if r["item"] else "")
        )
        output.append(f"⭐ 相似度: {r['score']:.1%}")
        output.append(f"📄 文件:  {r['file']}")
        output.append(f"\n{r['snippet']}")

    return "\n".join(output)


def main():
    searcher = MarkdownSemanticSearch(docs_dir="./weekly/docs")

    # 索引
    searcher.index_documents()

    # 交互式搜索
    print("\n" + "=" * 70)
    print("🔍 阮一峰周刊语义搜索")
    print("=" * 70)

    while True:
        query = input("\n请输入搜索内容（q 退出）:  ").strip()
        if query.lower() == "q":
            break

        results = searcher.search(query, top_k=5)
        print(format_results(results))


if __name__ == "__main__":
    main()
