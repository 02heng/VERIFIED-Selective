from claude_sampler import ClaudeSampler
from test import SimpleQAEval
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", type=str, required=True, help="OpenRouter API密钥")
    parser.add_argument("--num_examples", type=int, default=10, help="测试样例数量")
    args = parser.parse_args()

    # 初始化评估器和采样器
    sampler = ClaudeSampler(api_key=args.api_key)
    grader = ClaudeSampler(api_key=args.api_key)
    
    try:
        evaluator = SimpleQAEval(grader_model=grader, num_examples=args.num_examples)
        results = evaluator(sampler)
        print("评估完成！")
    except Exception as e:
        print(f"评估过程中出现错误: {e}")

if __name__ == "__main__":
    main()