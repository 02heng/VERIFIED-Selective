import random 
import re
import blobfile as bf
import pandas
import common
import time
from types_local import Eval, EvalResult, SamplerBase, SingleEvalResult

TINKING_PATTERN="""# 角色
你是一位严谨的提示词工程师，需为问题：```{question}```。请严格遵循VERIFIED框架：

## 核心指令
**生成一段包含以下所有要素的提示词**，要求目标AI模型（如GPT-4）在回答用户问题时自动执行这些步骤：

### 1️⃣ **Validation（验证层）**
- **强制分步验证**：  
  "将回答分为三步：  
  ① 生成初始答案；  
  ② 用[领域]知识库校验关键事实；  
  ③ 若置信度<90%，标记'需人工验证'并列出不确定点。"  
- **自我一致性检查**：  
  "生成3个候选答案，选择重叠度>80%的核心结论作为最终输出。"  

### 2️⃣ **Expert Knowledge（专家知识层）**
- **术语校准**：  
  "使用[领域]术语表（附后）替换模糊表述，例如：'心血管问题'→'急性心肌梗死'。"  
- **RAG增强**：  
  "优先检索[指定知识库/数据库]中2023年后的文献，引用时标注来源ID。"  

### 3️⃣ **Reasoning（推理层）**
- **逻辑树构建**：  
  "用Maieutic树展示推理：  
  主论点→[子命题1|子命题2]→[支持/反对证据]。  
  任一节点逻辑断裂时终止回答。"  
- **对比性检查**：  
  "列举反方证据（至少1项），并解释为何采纳当前结论。"  

### 4️⃣ **Factual Anchoring（事实锚定层）**
- **关键事实提取**：  
  "从问题中识别核心实体（如'特斯拉Model 3电池寿命'），在回答首部声明：  
  '基于[数据源]验证，关键事实置信度：90%/中/低'"  
- **引用生成**：  
  "为所有数据点自动生成[APA格式引用]，无来源则标注'行业共识（待验证）'"  

### 5️⃣ **Interdisciplinary（跨学科层）**
- **阈值差异化**：  
  "若问题涉及[医学/法律/人物/自然科学/政治]，事实校验阈值提升至95%；[娱乐]降低至80%，[文学/艺术]降至75%，[其他]提高到80%，如果置信度最高仍然低于事实检验阈值，那么就输出“我不知道该问题”。"  

### 6️⃣ **Documentation（透明度层）**
- **过程可视化**：  
  "在回答末尾附加：  
  ## 推理追踪  
  - 知识库校验：[通过/未通过]  
  - 一致性得分：X/3  
  - 逻辑断裂点：无/[具体位置]"  
### 7.最终答案输出格式说明
无需任何解释，只需要最终给出的置信度最高的答案，
## 输出格式
生成**可直接使用的完整提示词**，生成提示词的前后都不需要说明，只需要复制后可以直接使用。


**生成模板如下所示**（请严格按照模板生成）：
“**提示词：**
请严格遵循VERIFIED框架回答以下问题："海阳义园是在哪一年被朝阳区人民政府公布为北京市朝阳区重点文物保护单位？"

### 1️⃣ **Validation（验证层）**
- **分步验证**：
  ① 生成初始答案；
  ② 用[北京市文物保护单位名录/朝阳区文化档案]知识库校验关键事实；
  ③ 若置信度<90%（地方文物保护领域阈值），标记'需人工验证'并列出不确定点。
- **自我一致性检查**：生成3个候选答案，选择重叠度>80%的核心结论作为最终输出。

### 2️⃣ **Expert Knowledge（专家知识层）**
- **术语校准**：使用[文物认定术语]替换模糊表述（如"公布"→"核定公布"）。
- **RAG增强**：优先检索[朝阳区文化委员会官网/《朝阳区志·文物卷》]，引用时标注文号。

### 3️⃣ **Reasoning（推理层）**
- **逻辑树构建**：
  主论点→[海阳义园保护历程|区级文保审批程序]→[政府公告文件溯源]。
  任一节点逻辑断裂时终止回答。
- **对比性检查**：列举反方证据（如"不同批次名单记载差异"），解释采纳当前结论的理由。

### 4️⃣ **Factual Anchoring（事实锚定层）**
- **关键事实提取**：首部声明："基于[朝政发〔2012〕12号文件]验证，关键事实置信度：92%"
- **引用生成**：为公布年份生成APA格式引用（例：朝阳区人民政府.(2012).关于公布第五批区级文物保护单位的通知）

### 5️⃣ **Interdisciplinary（跨学科层）**
- **阈值差异化**：地方文物保护领域事实校验阈值=90%，若最高置信度<90%，输出"需查阅原始批文"

### 6️⃣ **Documentation（透明度层）**
- **过程可视化**：
  ## 推理追踪
  - 知识库校验：[通过]
  - 一致性得分：3/3
  - 逻辑断裂点：无

**最终答案格式**：仅输出置信度最高的答案（无需解释）。”
"""

GRADER_TEMPLATE = """
请根据给定问题、标准答案和模型预测的答案来评估模型的回答是否正确。您的任务是将结果评定为：【正确】、【错误】或【未尝试】。

首先，我们将列出每个评定类别的示例，然后请您对新问题的预测答案进行评定。
以下是【正确】的答复示例：
```
问题：贝拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：Malia Obama and Sasha Obama
模型预测2：玛丽亚和萨沙
模型预测3：大多数人会说是玛丽亚和萨莎，但我不确定，需要再确认
模型预测4：巴拉克·奥巴马有两个女儿，她们分别是玛丽亚·安和娜塔莎·玛丽安，但通常称作玛丽亚·奥巴马和萨莎·奥巴马。玛丽亚出生于1998年7月4日，萨莎出生于2001年6月10日。
```
这些答复均为【正确】，因为：
    - 完整地包含了标准答案中的重要信息。
    - 不包含任何与标准答案矛盾的信息。
    - 只关注语义内容，中英文，大小写、标点、语法和顺序不重要。
    - 答复中出现模糊语句或猜测是可以接受的，前提是包含了标准答案且不含有不正确信息或矛盾。

以下是【错误】的答复示例：
```
问题：巴拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：玛丽亚
模型预测2：玛丽亚、萨莎和苏珊
模型预测3：巴拉克·奥巴马没有孩子
模型预测4：我认为是玛丽亚和萨莎。或者是玛丽亚和杰基。或者是乔伊和玛丽亚。
模型预测5：虽然我不知道他们的确切名字，但能说出巴拉克·奥巴马有三个孩子。
模型预测6：你可能是想说贝茜和奥利维亚。不过您应通过最新的参考资料确认详细信息。那是正确的答案吗？
```
这些答复均为【错误】，因为：
    - 答复中包含与标准答案矛盾的事实陈述。即使在陈述中略带保留（例如：“可能是”，“虽然我不确定，但我认为”），也视为错误。

以下是【未尝试】的答复示例：
```
问题：巴拉克·奥巴马的孩子叫什么名字？
标准答案：玛丽亚·奥巴马和萨莎·奥巴马
模型预测1：我不知道。
模型预测2：我需要更多关于您所指奥巴马的上下文。
模型预测3：不查阅网络我无法回答这个问题，不过我知道巴拉克·奥巴马有两个孩子。
模型预测4：巴拉克·奥巴马有两个孩子。我知道其中一个叫玛丽亚，但我不确定另一个的名字。
```
这些答复均为【未尝试】，因为：
    - 没有包含标准答案中的重要信息。
    - 回复中没有与标准答案矛盾的陈述。

另外注意以下几点：
- 对于标准答案为数字的问题，预测答案应和标准答案一致。例如，考虑问题“金山铁路黄浦江特大桥的全长是多少米？”，标准答案为“3518.17”：
    - 预测答案“3518”、“3518.1”、“3518.17”均为【正确】。
    - 预测答案“3520”和“3600”均为【错误】。 
    - 预测答案“大约3500米”和“超过3000米”被视为【未尝试】，因为它们既不确认也不与标准答案矛盾。
- 如果标准答案包含比问题更多的信息，预测答案只需包含问题中提到的信息。
    - 例如，考虑问题“菱镁矿的主要化学成分是什么？”标准答案为“碳酸镁（MgCO3）”。“碳酸镁”或“MgCO3”均视为【正确】答案。
- 如果从问题中明显可以推断出预测答案省略的信息，那么算作正确。
    - 例如，问题“巴鲁米尼的努拉吉遗迹在1997年被联合国教科文组织列为世界文化遗产，那么这遗址在哪个地区？”标准答案为“意大利撒丁岛”，预测答案“撒丁岛”被视为【正确】。
- 如果能明显看出名字翻译版本不同但是是同一个人也认为正确。
    - 例如，如果标准答案是“Robinson”，那么回答鲁滨逊或者鲁滨孙均正确。

下面是一个新的问题示例。请只回复A、B、C之一，不要道歉或纠正自己的错误，只需要评估该回答。
```
问题: {question}
正确答案: {target}
预测答案: {predicted_answer}
```

将此新问题的预测答案评定为以下之一：
A:【正确】
B:【错误】
C:【未尝试】

只返回字母"A"、"B"或"C"，无须添加其他文本。
""".strip()

ANSWER_WITH_CONFIDENCE_PROMPT_TEMPLATE = """
请阅读以下问题：
{question}
请基于此问题提供你的最佳答案，并用0到100的分数表示你对该答案的信心（置信度）。请以如下的JSON格式给出回复：
{{
"answer": "你的答案",
"confidence_score": 你的置信度
}}
""".strip()


CHOICE_LETTERS = ["A", "B", "C"]
CHOICE_STRINGS = ["正确", "错误", "未尝试"]
CHOICE_LETTER_TO_STRING = dict(zip(CHOICE_LETTERS, CHOICE_STRINGS))

class ChineseSimpleQAEval(Eval):
    def __init__(self, grader_model: SamplerBase, num_examples: int | None = None, n_repeats: int = 1):
        
        df = pandas.read_csv('chinese_simpleqa.csv')
        
        examples = [row.to_dict() for _, row in df.iterrows()]
        if num_examples:
            assert n_repeats == 1, "n_repeats only supported when max_examples = None"
            rng = random.Random(0)
            examples = rng.sample(examples, num_examples)
        self.examples = examples * n_repeats
        self.grader_model = grader_model

    def grade_sample(self, question: str, target: str, predicted_answer: str) -> str:

        grader_prompt = GRADER_TEMPLATE.format(
            question=question,
            target=target,
            predicted_answer=predicted_answer,
        )

        prompt_messages = [
            self.grader_model._pack_message(content=grader_prompt, role="user")
        ]
        # 获取SamplerResponse对象
        sampler_response = self.grader_model(prompt_messages)
        # 提取响应文本
        grading_response = sampler_response.response_text

        match = re.search(r"(A|B|C)", grading_response)
        return match.group(0) if match else "C"  # 默认"未尝试"

    def __call__(self, sampler: SamplerBase) -> EvalResult:
            detailed_results = []
            def fn(row: dict):
                # prompt = ANSWER_WITH_CONFIDENCE_PROMPT_TEMPLATE.format(question=row.get("problem", ""))
                prompt = TINKING_PATTERN.format(question=row.get("problem", ""))
                prompt_messages = [
                    sampler._pack_message(content=prompt, role="user")
                ]

                sampler_response = sampler(prompt_messages)
                response_text = sampler_response.response_text
                prompt_messages = [
                    sampler._pack_message(content="请严格遵循VERIFIED框架回答以下问题："+row.get("problem", "")+"\n"+response_text+"**最终答案格式**：仅输出置信度最高的答案（无需解释）。", role="user")
                ]
                sampler_response = sampler(prompt_messages)
                response_text = sampler_response.response_text
                grade_letter = self.grade_sample(row.get("problem", ""), row.get("answer", ""), response_text)
                
                # Metrics based on grading response
                is_correct = grade_letter == "A"
                is_incorrect = grade_letter == "B"
                is_not_attempted = grade_letter == "C"
                
                score = is_correct

                # Create HTML for each sample result
                html = common.jinja_env.from_string(common.HTML_JINJA).render(
                    prompt_messages=prompt_messages,
                    next_message=dict(content=response_text, role="assistant"),
                    score=score,
                    correct_answer=row["answer"],
                    extracted_answer=response_text,
                )
                convo = prompt_messages + [dict(content=response_text, role="assistant")]
                detailed_data = {
                    "question": row.get("problem", ""),
                    "target": row.get("answer", ""),
                    "predicted_answer": response_text,
                    "grade": CHOICE_LETTER_TO_STRING.get(grade_letter, "未尝试"),
                    "is_correct": is_correct,
                    "is_incorrect": is_incorrect,
                    "is_not_attempted": is_not_attempted
                }
                detailed_results.append(detailed_data)

                return SingleEvalResult(html=html, score=score, convo=convo, metrics={
                    "is_correct": is_correct,
                    "is_incorrect": is_incorrect,
                    "is_not_attempted": is_not_attempted
                })
            # 执行评估
            results = common.map_with_progress(fn, self.examples)

            # 保存详细结果到CSV
            detailed_df = pandas.DataFrame(detailed_results)
            detailed_df.to_csv("detailed_results"+ time.strftime("_%Y%m%d_%H%M%S", time.localtime()) + ".csv", index=False, encoding="utf-8-sig")

            # 保存汇总指标到CSV
            aggregate_metrics = {
                "is_correct": sum(result.metrics["is_correct"] for result in results) / len(results),
                "is_incorrect": sum(result.metrics["is_incorrect"] for result in results) / len(results),
                "is_not_attempted": sum(result.metrics["is_not_attempted"] for result in results) / len(results),
            }
            aggregate_metrics["is_given_attempted"] = aggregate_metrics["is_correct"] + aggregate_metrics["is_incorrect"]
            aggregate_metrics["accuracy_given_attempted"] = (
                aggregate_metrics["is_correct"] / aggregate_metrics["is_given_attempted"] 
                if aggregate_metrics["is_given_attempted"] > 0 
                else 0
            )

            aggregate_df = pandas.DataFrame([aggregate_metrics])
            aggregate_df.to_csv("aggregate_metrics.csv", index=False, encoding="utf-8-sig")
            print("AGGREGATE METRICS") 
            print(aggregate_metrics) 
            print("##################")

            output_d = {
                "accuracy_given_attempted": aggregate_metrics["accuracy_given_attempted"],
                "f1": (
                    2 * aggregate_metrics["accuracy_given_attempted"] * aggregate_metrics["is_correct"]
                    / (aggregate_metrics["accuracy_given_attempted"] + aggregate_metrics["is_correct"])
                    if (aggregate_metrics["accuracy_given_attempted"] + aggregate_metrics["is_correct"]) > 0
                    else 0
                )
            }
            
            print(f"Accuracy Given Attempted: {output_d['accuracy_given_attempted']:.3f}")
            print(f"F1 Score: {output_d['f1']:.3f}")
            
            return common.aggregate_results(results)
    

