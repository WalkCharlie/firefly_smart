import marimo

__generated_with = "0.23.5"
app = marimo.App(width="full", app_title="", sql_output="native")

with app.setup:
    import marimo as mo
    import io
    import pandas as pd

    from unstructured.partition.docx import partition_docx
    from unstructured.chunking.title import chunk_by_title
    from unstructured.staging.base import convert_to_dataframe

    import lancedb

    import tomllib
    import asyncio

    from collections import namedtuple

    PROJECT_ROOT = mo.notebook_dir()

    DB_ROOT = PROJECT_ROOT / "vector_store"
    # DB_ROOT.mkdir(exist_ok=True)
    PROMPT_DIR = PROJECT_ROOT / "prompts"

    CONFIG_DIR = PROJECT_ROOT / "config"

    db_folders = {item.stem for item in DB_ROOT.glob("*")}

    watch_prompts = mo.watch.directory(PROMPT_DIR)

    RagOutput = namedtuple(
        typename="RagOutput", field_names=["task", "reply", "context"]
    )


@app.cell
def _(resume, uri):
    mo.hstack([resume, uri])
    return


@app.cell(hide_code=True)
def _():
    files = mo.ui.file(
        filetypes=[".docx"],
        kind="area",
        label="上传待处理的docx文件",
        multiple=True,
    )
    resume = mo.ui.switch(value=True, label="沿用存档数据")
    uri = mo.ui.text(
        value="ex_lancedb",
        placeholder="默认或输入存储文件名",
        label="向量数据库标识",
    )

    mo.vstack([mo.md(f"已存档的数据库{db_folders}"), files])
    return files, resume, uri


@app.cell
def _(chunk_opts):
    mo.md(f"""
    /// details | 缺省设置
    {chunk_opts} 
    Has value: {chunk_opts.value}")
    ///
    """)
    return


@app.cell
def _():
    mo.md("# Process docs") if mo.app_meta().mode == "edit" else None
    return


@app.cell
def _():
    chunk_opts = (
        mo.md("""
    {max_chars} {new_after_n_chars} {overlap}
    """)
        .batch(
            max_chars=mo.ui.number(
                start=300, step=20, stop=800, value=600, label="最大字符数"
            ),
            new_after_n_chars=mo.ui.number(
                start=300, step=20, stop=800, value=500, label="软上限字符数"
            ),
            overlap=mo.ui.number(
                start=50, step=10, stop=200, value=100, label="重叠字符数"
            ),
        )
        .form(label="分块设置")
    )
    return (chunk_opts,)


@app.function
def chunk_doc_to_df(
    file,
    max_chars: int = 600,
    new_after_n_chars: int = 500,
    overlap: int = 100,
):
    with io.BytesIO(file.contents) as f:
        elements = partition_docx(file=f)
    # with open("mydoc.docx", "rb") as f:
    #     elements = partition_docx(file=f)
    chunks = chunk_by_title(
        elements,
        max_characters=max_chars,
        new_after_n_chars=new_after_n_chars,
        overlap=overlap,
        multipage_sections=True,
    )
    # for chunk in chunks:
    #     print(chunk)
    #     print("\n\n" + "-"*80)

    df = convert_to_dataframe(chunks)[["type", "element_id", "text"]]
    df["source"] = file.name
    print(f"{file.name} processed!")

    return df


@app.cell
def _():
    from lancedb.pydantic import LanceModel, Vector
    from lancedb.embeddings import get_registry

    func = (
        get_registry()
        .get("ollama")
        .create(
            name="bge-m3:latest",
            device="gpu",
            embed_instruction="为中文检索任务生成文档嵌入向量：",
            query_instruction="为中文检索任务生成查询嵌入向量：",
        )
    )


    class Words(LanceModel):
        type: str = func.SourceField()
        element_id: str = func.SourceField()
        text: str = func.SourceField()
        vector: Vector(func.ndims()) = func.VectorField(source_field="text")
        source: str = func.SourceField()
        tokens: str = func.SourceField()

    return (Words,)


@app.function
def clean_up_text_col(series: pd.Series) -> pd.Series:
    # 只保留：英文 + 数字 + 全部汉字
    series = series.str.replace(r"[^a-zA-Z0-9一-龥]", " ", regex=True)
    # 多个空格合并为一个
    series = series.str.replace(r"\s+", " ", regex=True).str.strip()

    return series.fillna("")


@app.cell
def _(Words):
    # from lancedb.index import FTS
    import jieba_next as jieba


    def tokenize_text(df):
        ser = clean_up_text_col(df["text"])
        df["tokens"] = ser.apply(lambda x: " ".join(jieba.lcut(x)))

        return df


    def create_table_from_files(
        db: lancedb.LanceDBConnection,
        files,
        resume=True,
        chunk_opts: dict | None = None,
        index_field: str = "tokens",
    ):
        if resume:
            table = db.open_table("words")
            print("Use old table words")
        else:
            table = db.create_table("words", schema=Words, mode="overwrite")

            if chunk_opts is None:
                df = pd.concat(
                    [chunk_doc_to_df(file) for file in files], ignore_index=True
                )
            else:
                df = pd.concat(
                    [chunk_doc_to_df(file, **chunk_opts) for file in files],
                    ignore_index=True,
                )
            if index_field == "tokens":
                df = tokenize_text(df)
                table.add(df)
                table.create_fts_index(index_field, base_tokenizer="whitespace")
            else:
                table.add(df)
                table.create_fts_index(index_field)

            # table.list_indices()
            print(f"table created!")

        return table

    return (create_table_from_files,)


@app.cell(hide_code=True)
def _(create_table_from_files, files, resume, uri):
    resumable = (uri.value in db_folders) and resume.value

    allow = files.value or resumable

    mo.stop(not allow, mo.md("先上传文档 或 沿用上次文档数据"))

    db = lancedb.connect(DB_ROOT / uri.value)
    # uri = "memory://"
    table = create_table_from_files(db, files.value, resumable)
    return (table,)


@app.cell
def _(files):
    # query = mo.ui.text(value="招标文件", label="查询")
    filter_text = mo.ui.text(value="", label="过滤关键词")
    # source = mo.ui.dropdown([f.name for f in files.value], label="源文件")
    query_form = (
        mo.md("""
    {source} {query} 
    """)
        .batch(
            source=mo.ui.dropdown(
                [f.name for f in files.value],  # + ["fulltext"],
                value=None,
                label="源文件",
            ),
            query=mo.ui.text(value="", placeholder="输入查询内容", label="查询"),
        )
        .form(label="检索条件")
    )
    # mo.hstack([qury, filter_text, source], justify="start")
    return filter_text, query_form


@app.cell
def _(filter_text, query_form):
    mo.md(f"""
    /// details | 查询面板
    {mo.vstack([query_form, mo.md(f"Has value: {query_form.value}"), filter_text])}
    ///
    """)
    return


@app.cell
def _(filter_text, query_form, table):
    mo.stop(not query_form.value)

    if query_form.value["source"] is None:
        retrieved_df = (
            table.search(query_form.value["query"], query_type="hybrid")
            .select(["text", "source"])
            .where(f"text LIKE '%{filter_text.value}%'")
            .to_pandas()[["text", "source"]]
        )
    else:
        retrieved_df = (
            table.search(query_form.value["query"], query_type="hybrid")
            .select(["text", "source"])
            .where(f"source='{query_form.value['source']}'", prefilter=True)
            .to_pandas()[["text", "source"]]
        )

    retrieved_df
    return


@app.cell
def _():
    # actual = (
    #     table.search(query.value, query_type="hybrid")
    #     .where(f"text LIKE '%{filter_text.value}%'")
    #     .to_pydantic(Words)
    # )
    # for item in actual:
    #     print(item.text)
    #     print("*" * 60)
    return


@app.cell
def _():
    # rag_headline = mo.hstack(
    #     [mo.md("# RAG"), one_report, multi_reports],
    #     justify="start",
    #     align="center",
    # )
    # mo.md(f"""
    # {rag_headline}
    # /// details | 选择一个或多个提示词文件来生成报告
    # {prompt_files}
    # ///
    # {md_text}

    # """)
    return


@app.cell
def _():
    mo.md(r"""
    # RAG Report
    """)
    return


@app.cell
def _(prompt_files):
    mo.md(f"""
    /// details | 选择一个或多个提示词文件来生成报告
    {prompt_files} 
    ///
    """)
    return


@app.cell
def _():
    watch_prompts

    prompt_files = mo.ui.file_browser(
        initial_path=PROMPT_DIR,
        filetypes=[".toml"],
        multiple=True,
        restrict_navigation=True,
        # label="选择生成报告的提示词文件",
    ).form()
    return (prompt_files,)


@app.cell
def _(Words, agent, table):
    async def rag(
        question: str, keyword: str = None, source=None, task: str = None
    ):
        splited = question.split(sep=":", maxsplit=1)
        query, instruction = splited[0].strip(), splited[-1].strip()

        if source is not None:
            docs = table.search(query, query_type="hybrid").where(
                f"source like '%{source}%'", prefilter=True
            )
        elif keyword is None:
            docs = table.search(query, query_type="hybrid")
        else:
            docs = table.search(query, query_type="hybrid").where(
                f"text LIKE '%{keyword}%'"
            )

        docs = docs.limit(3).to_pydantic(Words)

        context = "\n\n".join([item.text for item in docs])

        prompt = f"Context: {context}\n\nQuestion: {instruction}\n\nAnswer:"

        response = await agent.run(prompt)
        print(response.usage())

        reply = response.output.strip()

        return RagOutput(task, reply, context)
        # return reply
    return (rag,)


@app.cell
def _(prompt_files, rag):
    async def run_tasks(val):
        ragtasks = [
            rag(**task) for task in get_rag_tasks(prompt_files.path(index=-1))
        ]

        rag_outputs = await asyncio.gather(*ragtasks)
        return pd.DataFrame(rag_outputs, columns=["task", "reply", "context"])

    return


@app.cell
async def _(prompt_files, rag):
    # prompt_exists = prompt_files.name() is not None
    single = len(prompt_files.value) == 1
    mo.stop(not single)

    ragtasks = [rag(**task) for task in get_rag_tasks(prompt_files.value[0].path)]

    rag_outputs = await asyncio.gather(*ragtasks)
    report = pd.DataFrame(rag_outputs, columns=["task", "reply", "context"])
    _table = mo.ui.table(report)

    _table
    return


@app.cell
def _(rag):
    async def exec_tasks(path):
        ragtasks = [rag(**task) for task in get_rag_tasks(path)]

        rag_outputs = await asyncio.gather(*ragtasks)

        return path.stem, pd.DataFrame(
            rag_outputs, columns=["task", "reply", "context"]
        )

    return (exec_tasks,)


@app.cell
async def _(exec_tasks, prompt_files):
    mo.stop(not len(prompt_files.value) > 1)

    paths = [info.path for info in prompt_files.value]
    coroutines = [exec_tasks(path) for path in paths]

    _outputs = await asyncio.gather(*coroutines)

    _tables = mo.ui.tabs(dict(_outputs))
    # mo.md(f"""
    # ## 多选报告
    # {_tables}""")
    _tables
    return


@app.cell(disabled=True)
def _(capacity, location, owner):
    mo.md(f"""
    # 招标文件分析报告

    ## 一般信息
    - 业主： {owner}
    - 地址: {location}
    - 机组大小：{capacity}

    ## 冻死的

    ##
    """)
    return


@app.cell
def _():
    # from docxtpl import DocxTemplate

    # doc = DocxTemplate(r"C:\Users\firef\Documents\小数据宣言.docx")
    # sd = doc.new_subdoc(r"C:\Users\firef\Documents\汪予彤.docx")
    # context = {
    #     "name": " WangBo ",
    #     "value": " AI Engineering.rst ",
    #     "living_in_town": False,
    #     "mysubdoc": sd,
    # }

    # doc.render(context)
    # doc.save("generated_doc.docx")
    return


@app.cell
def _():
    mo.md(r"""
    # ChatRoom
    """)
    return


@app.cell(hide_code=True)
def _(Words, agent, table):
    async def rag_model(messages, config):
        # history = [msg.content.strip() for msg in messages])
        # print(messages)
        question = messages[-1].content

        splited = question.split(sep=":", maxsplit=1)
        query, instruction = splited[0].strip(), splited[-1].strip()

        docs = (
            table.search(query, query_type="hybrid")
            .limit(3)
            # .where(f"text LIKE '%{filter_text.value}%'")
            .to_pydantic(Words)
        )

        context = "\n\n".join([item.text for item in docs])

        prompt = f"Context: {context}\n\nQuestion: {instruction}\n\nAnswer:"

        response = await agent.run(prompt)
        print(response.usage())

        return response.output


    mo.ui.chat(
        rag_model,
        prompts=[
            "招标文件的业主谁？",
            "项目地址是哪里？",
            "招标文件涉及的是什么项目?",
            "SO2脱除率",
        ],
        # show_configuration_controls=True,
        # allow_attachments=True
        max_height=300,
    )
    return


@app.cell
def _():
    mo.md(r"""
    # dependencies
    """)
    return


@app.cell
def _():
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider

    # from pydantic_ai.providers.moonshotai
    from pydantic_ai import Agent  # ModelRetry, RunContext, Tool

    model_names, providers = get_config()

    provider_mapping = {
        "ollama": OllamaProvider(base_url="http://localhost:11434/v1"),
    }
    provider_mapping.update(
        {key: LiteLLMProvider(**val) for key, val in providers.items()}
    )
    return Agent, OpenAIChatModel, model_names, provider_mapping


@app.cell
def _(model_names, provider_mapping):
    model_config = (
        mo.md("""
    {model_name}{provider}
       """)
        .batch(
            model_name=mo.ui.dropdown(
                model_names,
                value="THUDM/GLM-4-9B-0414",
                label="模型名称",
            ),
            provider=mo.ui.dropdown(
                provider_mapping.keys(),
                value="siliconflow",
                label="供应商",
            ),
        )
        .form("AI Features")
    )

    model_config
    return (model_config,)


@app.cell
def _(Agent, OpenAIChatModel, model_config, provider_mapping):
    model = OpenAIChatModel(
        **setup_model_config(model_config.value, provider_mapping)
    )


    agent = Agent(
        model,
        instructions="你是文件分析师，擅长关键信息提取，回答力求简洁,准确。",
    )

    # @agent.instructions
    # def initial_plant_performence_analysis():
    #     return response.new_messages()
    return (agent,)


@app.function
def get_config(filepath="ai.toml"):
    filepath = CONFIG_DIR / filepath

    with open(filepath, "rb") as f:
        config = tomllib.load(f)

    models = config["ai"]["models"]

    model_names = models["cloud"] + models["local"]

    providers = config["ai"]["providers"]

    return (model_names, providers)


@app.function
def setup_model_config(model_config, provider_mapping):
    try:
        provider_key = model_config["provider"]

        config = {**model_config, "provider": provider_mapping[provider_key]}
        print(f"更新模型为{model_config}")
    except Exception as e:
        print(e, "默认配置THUDM/GLM-4-9B-0414", sep="\n")
        config = {
            "model_name": "THUDM/GLM-4-9B-0414",
            "provider": provider_mapping["siliconflow"],
        }
    return config


@app.function
def get_rag_tasks(filepath="prompts/default.toml"):
    print(filepath)

    with open(filepath, "rb") as f:
        config = tomllib.load(f)

    return config["rag"]


if __name__ == "__main__":
    app.run()
