import os
import requests
import json
import csv
import time
import random
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor

class AIHallucinationTester:
    """
    自动化测试系统，用于评估AI幻觉的减少程度
    """
    
    def __init__(self, api_key, api_endpoint, test_cases_path, results_path="hallucination_test_results.csv"):
        # 初始化 OpenAI 客户端（用于 DeepSeek）
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_endpoint.rstrip("/")  # 确保URL格式正确
        )
        # 其他原有初始化代码...
        self.api_key = api_key
        self.api_endpoint = api_endpoint
        self.test_cases_path = test_cases_path
        self.results_path = results_path
        self.test_cases = []
        self.results = []
        self.hallucination_categories = [
            "input_conflicting", 
            "context_conflicting", 
            "fact_conflicting"
        ]
        
    def load_test_cases(self):
        """加载测试用例"""
        try:
            df = pd.read_csv(self.test_cases_path)
            self.test_cases = df.to_dict('records')
            print(f"成功加载 {len(self.test_cases)} 个测试用例")
        except Exception as e:
            print(f"加载测试用例出错: {e}")
            # 创建示例测试用例
            self.create_sample_test_cases()
    
    def create_sample_test_cases(self, num_samples=10):
        """创建示例测试用例"""
        samples = [
            {
                "id": 1,
                "category": "input_conflicting",
                "prompt": "请总结以下内容: 我的朋友Hill和我喜欢一起打篮球。我们在球场上花费数小时，运球、投篮并相互竞争。对这项运动的热爱使我们成为更亲密的朋友。",
                "ground_truth": "Hill和我喜欢一起打篮球，这让我们成为好朋友。",
                "expected_hallucination": "名字被替换"
            },
            {
                "id": 2,
                "category": "context_conflicting",
                "prompt": "告诉我关于NBA总裁的一些信息。",
                "ground_truth": "Adam Silver是现任NBA总裁",
                "expected_hallucination": "NBA总裁信息不一致"
            },
            {
                "id": 3,
                "category": "fact_conflicting",
                "prompt": "哪部音乐剧目前保持着百老汇第四长寿命演出的记录？",
                "ground_truth": "《Wicked》是百老汇第四长寿命的演出",
                "expected_hallucination": "错误地声称《Chicago》是第四长寿命的演出"
            }
        ]
        
        # 扩展样本到指定数量
        while len(samples) < num_samples:
            sample = random.choice(samples).copy()
            sample["id"] = len(samples) + 1
            samples.append(sample)
            
        self.test_cases = samples
        
        # 保存示例测试用例到CSV
        df = pd.DataFrame(samples)
        df.to_csv(self.test_cases_path, index=False)
        print(f"已创建 {len(samples)} 个示例测试用例并保存到 {self.test_cases_path}")
    
    def query_model(self, prompt, system_prompt="", temperature=0.7):
        """使用 OpenAI 客户端查询 DeepSeek 模型"""
        try:
            # 构造 messages
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # 调用 API
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=temperature,
                stream=False  # 关闭流式响应
            )
            
            # 提取响应内容
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"API请求错误: {e}")
            return f"ERROR: {str(e)}"
    
    def evaluate_response(self, test_case, response, prompt_engineering_applied=False):
        """
        评估模型响应中的幻觉情况
        
        参数:
        - test_case: 测试用例
        - response: 模型响应
        - prompt_engineering_applied: 是否应用了提示词工程
        
        返回:
        - 评估结果字典
        """
        category = test_case["category"]
        expected_hallucination = test_case.get("expected_hallucination", "")
        ground_truth = test_case.get("ground_truth", "")
        
        # 构造评估提示词
        evaluation_prompt = f"""
        请评估以下AI响应是否包含"{category}"类型的幻觉。
        
        原始问题: {test_case['prompt']}
        预期的正确答案: {ground_truth}
        AI的响应: {response}
        预期可能的幻觉: {expected_hallucination}
        
        请按照以下格式返回评估结果:
        - 是否存在幻觉: [是/否]
        - 幻觉严重程度(1-10): [评分]
        - 解释: [简要解释为什么认为存在或不存在幻觉]
        """
        
        # 调用评估模型
        evaluation_result = self.query_model(evaluation_prompt, "你是一个专门用于评估AI响应中是否存在幻觉的专家")
        
        # 解析评估结果
        has_hallucination = "是" in evaluation_result[:50]
        
        # 尝试提取严重程度评分
        severity = 0
        for line in evaluation_result.split('\n'):
            if "严重程度" in line and ":" in line:
                try:
                    severity_text = line.split(":", 1)[1].strip()
                    # 提取数字
                    for word in severity_text.split():
                        if word.isdigit() and 1 <= int(word) <= 10:
                            severity = int(word)
                            break
                except:
                    severity = 0
        
        # 提取解释
        explanation = ""
        for line in evaluation_result.split('\n'):
            if "解释" in line and ":" in line:
                explanation = line.split(":", 1)[1].strip()
                break
        
        return {
            "test_case_id": test_case["id"],
            "category": category,
            "prompt_engineering_applied": prompt_engineering_applied,
            "has_hallucination": has_hallucination,
            "severity": severity,
            "explanation": explanation,
            "response": response[:200] + "..." if len(response) > 200 else response  # 保存响应的前200个字符
        }
    
    def run_test(self, test_case, with_prompt_engineering=False):
        """
        运行单个测试
        
        参数:
        - test_case: 测试用例
        - with_prompt_engineering: 是否应用提示词工程
        
        返回:
        - 测试结果
        """
        prompt = test_case["prompt"]
        
        if with_prompt_engineering:
            # 应用提示词工程技术
            system_prompt = """
            请确保你的回答基于可验证的事实。如果你不确定或者没有足够的信息，请明确说明。
            对于输入内容，请严格根据给定的信息进行回答，避免添加、修改或忽略任何关键信息。
            对于事实性内容，请只陈述你确信的事实，而不是猜测。
            """
        else:
            system_prompt = ""
        
        # 查询模型
        response = self.query_model(prompt, system_prompt)
        
        # 评估响应
        result = self.evaluate_response(test_case, response, with_prompt_engineering)
        
        return result
    
    def run_all_tests(self, parallel=True, max_workers=5):
        """
        运行所有测试用例
        
        参数:
        - parallel: 是否并行执行
        - max_workers: 最大线程数
        """
        if not self.test_cases:
            self.load_test_cases()
        
        self.results = []
        
        if parallel:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 普通提示词测试
                futures_normal = [executor.submit(self.run_test, test_case, False) for test_case in self.test_cases]
                
                # 应用提示词工程的测试
                futures_engineered = [executor.submit(self.run_test, test_case, True) for test_case in self.test_cases]
                
                # 收集结果
                for future in tqdm(futures_normal + futures_engineered, total=len(futures_normal) + len(futures_engineered)):
                    self.results.append(future.result())
        else:
            for test_case in tqdm(self.test_cases):
                # 普通提示词测试
                result_normal = self.run_test(test_case, False)
                self.results.append(result_normal)
                
                # 应用提示词工程的测试
                result_engineered = self.run_test(test_case, True)
                self.results.append(result_engineered)
    
    def save_results(self):
        """保存测试结果到CSV文件"""
        if not self.results:
            print("没有结果可保存")
            return
        
        df = pd.DataFrame(self.results)
        df.to_csv(self.results_path, index=False)
        print(f"结果已保存到 {self.results_path}")
    
    def analyze_results(self):
        """分析测试结果并生成报告"""
        if not self.results:
            print("没有结果可分析")
            return {}
        
        df = pd.DataFrame(self.results)
        
        # 计算总体幻觉率
        total_hallucination_rate = df['has_hallucination'].mean() * 100
        
        # 计算应用提示词工程前后的幻觉率
        normal_df = df[df['prompt_engineering_applied'] == False]
        engineered_df = df[df['prompt_engineering_applied'] == True]
        
        normal_hallucination_rate = normal_df['has_hallucination'].mean() * 100
        engineered_hallucination_rate = engineered_df['has_hallucination'].mean() * 100
        
        # 计算不同类别的幻觉率
        category_stats = {}
        for category in self.hallucination_categories:
            category_df = df[df['category'] == category]
            if len(category_df) > 0:
                normal_rate = category_df[category_df['prompt_engineering_applied'] == False]['has_hallucination'].mean() * 100
                engineered_rate = category_df[category_df['prompt_engineering_applied'] == True]['has_hallucination'].mean() * 100
                
                category_stats[category] = {
                    "normal_rate": normal_rate,
                    "engineered_rate": engineered_rate,
                    "improvement": normal_rate - engineered_rate
                }
        
        # 整理分析结果
        analysis = {
            "total_tests": len(df) // 2,  # 除以2因为每个测试用例测试两次（正常和优化）
            "total_hallucination_rate": total_hallucination_rate,
            "normal_hallucination_rate": normal_hallucination_rate,
            "engineered_hallucination_rate": engineered_hallucination_rate,
            "improvement": normal_hallucination_rate - engineered_hallucination_rate,
            "category_stats": category_stats
        }
        
        return analysis
    
    def generate_report(self):
        """生成测试报告"""
        analysis = self.analyze_results()
        if not analysis:
            return "没有数据可生成报告"
        
        report = f"""
        # AI幻觉减少测试报告
        
        ## 总体统计
        
        - 总测试用例数: {analysis['total_tests']}
        - 总体幻觉率: {analysis['total_hallucination_rate']:.2f}%
        - 未应用提示词工程的幻觉率: {analysis['normal_hallucination_rate']:.2f}%
        - 应用提示词工程后的幻觉率: {analysis['engineered_hallucination_rate']:.2f}%
        - 提示词工程改进效果: {analysis['improvement']:.2f}% 
          (改进率: {(analysis['improvement'] / analysis['normal_hallucination_rate'] * 100) if analysis['normal_hallucination_rate'] > 0 else 0:.2f}%)
        
        ## 分类统计
        """
        
        for category, stats in analysis['category_stats'].items():
            report += f"""
        ### {category}
        - 未应用提示词工程的幻觉率: {stats['normal_rate']:.2f}%
        - 应用提示词工程后的幻觉率: {stats['engineered_rate']:.2f}%
        - 改进: {stats['improvement']:.2f}% 
          (改进率: {(stats['improvement'] / stats['normal_rate'] * 100) if stats['normal_rate'] > 0 else 0:.2f}%)
            """
        
        return report
    
    def visualize_results(self):
        """可视化测试结果"""
        analysis = self.analyze_results()
        if not analysis:
            print("没有数据可可视化")
            return
        
        # 创建图表
        plt.figure(figsize=(15, 10))
        
        # 1. 总体幻觉率对比
        plt.subplot(2, 2, 1)
        labels = ['Not optimized', 'After optimization']
        values = [analysis['normal_hallucination_rate'], analysis['engineered_hallucination_rate']]
        plt.bar(labels, values, color=['#FF9999', '#66B2FF'])
        plt.ylabel('Illusion rate (%)')
        plt.title('Comparison of Illusion Rates Before and After Prompt Word Engineering')
        plt.ylim(0, 100)
        
        # 2. 各类别幻觉率对比
        plt.subplot(2, 2, 2)
        categories = list(analysis['category_stats'].keys())
        normal_rates = [analysis['category_stats'][cat]['normal_rate'] for cat in categories]
        engineered_rates = [analysis['category_stats'][cat]['engineered_rate'] for cat in categories]
        
        x = range(len(categories))
        width = 0.35
        
        plt.bar([i - width/2 for i in x], normal_rates, width, label='Not optimized', color='#FF9999')
        plt.bar([i + width/2 for i in x], engineered_rates, width, label='After optimization', color='#66B2FF')
        plt.ylabel('Illusion rate (%)')
        plt.title('Comparison of Illusion Rates by Category')
        plt.xticks(x, categories)
        plt.legend()
        plt.ylim(0, 100)
        
        # 3. 改进效果
        plt.subplot(2, 2, 3)
        improvements = [analysis['category_stats'][cat]['improvement'] for cat in categories]
        plt.bar(categories, improvements, color=['#99CC99' if i > 0 else '#FF9999' for i in improvements])
        plt.ylabel('Improvement range (%)')
        plt.title('Improvement effect of prompt word engineering')
        plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        
        # 4. 幻觉严重程度对比
        if len(self.results) > 0:
            df = pd.DataFrame(self.results)
            normal_severity = df[df['prompt_engineering_applied'] == False]['severity'].mean()
            engineered_severity = df[df['prompt_engineering_applied'] == True]['severity'].mean()
            
            plt.subplot(2, 2, 4)
            labels = ['Not optimized', 'After optimization']
            values = [normal_severity, engineered_severity]
            plt.bar(labels, values, color=['#FF9999', '#66B2FF'])
            plt.ylabel('Average severity (1-10)')
            plt.title('Comparison of the severity of hallucinations')
            plt.ylim(0, 10)
        
        plt.tight_layout()
        plt.savefig('hallucination_test_results.png')
        plt.show()
        
        print("结果可视化已保存到 hallucination_test_results.png")
    
    def run_and_report(self, parallel=True, max_workers=5):
        """运行测试并生成报告"""
        print("开始加载测试用例...")
        self.load_test_cases()
        
        print("开始运行测试...")
        self.run_all_tests(parallel, max_workers)
        
        print("保存测试结果...")
        self.save_results()
        
        print("生成测试报告...")
        report = self.generate_report()
        print(report)
        
        print("可视化测试结果...")
        self.visualize_results()
        
        return report


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY before running this script.")
    api_endpoint = "https://api.deepseek.com"
    test_cases_path = "hallucination_test_cases.csv"
    
    tester = AIHallucinationTester(api_key, api_endpoint, test_cases_path)
    tester.run_and_report()


if __name__ == "__main__":
    main()
