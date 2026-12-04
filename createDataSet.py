import os
import json
from pathlib import Path
import random

def generate_instruction_dataset(image_folder, output_jsonl):
    """
    Generate an instruction fine-tuning dataset from images with labels in filenames.

    Args:
        image_folder (str): Path to the folder containing images.
        output_json (str): Path to save the output JSON dataset.
        user_content (str): User content for the conversation.
        assistant_content_template (str): Assistant content template with {label} placeholder.
    """
    # Get list of images in the folder
    image_folder_path = Path(image_folder)
    image_files = [f for f in image_folder_path.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']]

    # Initialize dataset
    dataset = []
    user_content_choice = ['请你帮我分析一下这个信号属于什么信号类型？','简要分析一下这是什么信号类型','请告诉我这是什么调制类型','帮我分析一下这是什么脉内调制方式',
                    '这是什么调制样式','请告诉我这是什么脉内调制样式','这是什么脉内调制样式？']

    assistant_content_prefix  = ['好的，接下来我将为你分析该信号的调制样式','好的，我明白了，我将为你分析信号的调制方式']
    assistant_content_suffix = {
        'NS':'根据时频图分析，信号的频率基本在多个脉冲之间维持不变，因此这个信号大概率是个单点频信号。',
        'BPSK':'根据时频图的特征来观察，这个信号脉内调制方式应该是相位编码。',
        'FFC':'根据时频图表现出来的特性，这个信号在脉冲之间表现出来频率快速变化的模式，因此他应该是一个频率捷变信号。',
        'FSK':'根据时频图表现出来的特点，信号有多个频率分量，所以该信号的脉内调制方式应该是频率编码FSK。',
        'FSW':'根据时频图表现出来的特点，该信号在脉冲之间表现出的是频率有规律递增或者递减的模式，所以该信号应该是一个脉间频率步进信号。',
        'LFM':'根据时频图表现出来的特点，该信号在多个脉冲之间频率范围基本没有变化，而在脉内则是单调递增或者递减的模式，因此他是一个线性调频信号。',
        'MFW':'根据时频图表现出来的特点，该信号在多个脉冲之间频率在单调变化，并且脉内的频率也在单调，因此他是一个调频步进信号。',
        'noise':'根据时频图表现出来的特性，该信号频率杂乱无章，应该是一个高斯白噪声信号。',
        }

    # Open JSONL file for writing
    try:
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            # Process each image
            for image_path in image_files:
                image_name = image_path.name
                label = image_name.split('_')[0]

                # Create assistant content by replacing {label} in the template
                # assistant_content = assistant_content_template.format(label=label)
                assistant_content = random.choice(assistant_content_prefix) + assistant_content_suffix[label]
                user_content = '<image>' + random.choice(user_content_choice)

                # Create conversation entry
                conversation = {
                    "conversations": [
                        {
                            "role": "user",
                            "content": user_content
                        },
                        {
                            "role": "assistant",
                            "content": assistant_content
                        }
                    ],
                    "image": image_name
                }

                # Write each conversation as a single JSON line
                json.dump(conversation, f, ensure_ascii=False)
                f.write('\n')  # Add newline for JSONL format

        print(f"Dataset successfully saved to {output_jsonl}")
    except Exception as e:
        print(f"Error saving JSONL file: {e}")


if __name__ == "__main__":
    # Example usage
    image_folder = "./dataset/sft_TFI_images"  # Path to your image folder
    output_json = "./dataset/sft_TFI_data.jsonl"  # Output JSON file path

    # Define user and assistant content
    user_content = "请描述图片中与雷达信号相关的特征。\n<image>"  # Customize this
    assistant_content_template = "图片显示的雷达信号标签为{label}，表示特定的信号调制类型。"  # Customize this, {label} will be replaced

    generate_instruction_dataset(image_folder, output_json)














