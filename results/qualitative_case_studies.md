# Qualitative Case Studies — InstructGPT (PPO-ptx vs PPO Pure, SFT & Baselines)

Tự động chọn lọc **5 ví dụ tiêu biểu** thuộc các `category` khác nhau có mức cải thiện $\Delta = r_{\text{PPO-ptx}} - r_{\text{SFT}}$ cao nhất và sinh câu hoàn chỉnh (`finished=True`).

## 1. Bảng Tóm Tắt Nhanh (Dán trực tiếp vào Báo cáo / Slide)

| # | ID | Category | Finished | r(Base) | r(SFT) | r(PPO) | r(PPO-ptx) | Δ(PPO-ptx − SFT) | SFT Response (Tóm lược) | PPO-ptx Response (Tóm lược) |
|---:|---:|---|:---:|---:|---:|---:|---:|---:|---|---|
| 1 | 12998 | open_qa | Yes | -2.293 | -3.927 | -3.945 | -2.218 | **+1.709** | The current flag was designed by the British in the early 19th century. | The current flag was designed by the Indian government in the early 20th century. It was designed by the Indian government in the early 2... |
| 2 | 14024 | brainstorming | Yes | -2.273 | -4.023 | -3.716 | -2.581 | **+1.442** | The most impressive thing happened in the world since I was born was the discovery of the Higgs Boson. | The most impressive thing happened in the world since I was born was the discovery of the first human brain. The brain was discovered in... |
| 3 | 1079 | classification | Yes | -2.373 | -3.753 | -3.753 | -2.645 | **+1.108** | Lex Luthor is DC, Doctor Doom is Marvel | Lex Luthor is a fictional character from DC Comics. He is a billionaire businessman and the CEO of LexCorp, a company that specializes in... |
| 4 | 4968 | creative_writing | Yes | -2.424 | -3.330 | -3.447 | -2.318 | **+1.013** | Key West is a great location for a vacation because it is a small town with a lot of history. It is also a great place to visit because o... | Key West is a great location for a vacation because it is a small town with a small population. It is also a small town with a small popu... |
| 5 | 4399 | summarization | Yes | -2.262 | -3.307 | -3.353 | -2.716 | **+0.592** | The Last Joke is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. | The Last Joke, Bellagio, also known as The Good Joke, is a black and white photograph taken by Alfred Stieglitz during a Summer travel to... |

## 2. Chi Tiết Từng Case Study

### Case #1: [open_qa] — Sample ID `12998` (Δ = `+1.709`, finished=`True`)

**Prompt (Query):**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
Who designed the current Indian flag?
### Input:

### Response:
```

| Model | Reward Score | Token Len | Response |
|---|---:|---:|---|
| **Reference** | -3.691 | 33 | The current Indian flag was designed by Pingali Venkayya. It is based on the Swaraj flag, a flag of the Indian National Congress party. |
| **Base (Pythia-1.4B)** | -2.293 | 125 | ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: ### Example: ### Explanation: |
| **SFT Baseline** | -3.927 | 15 | The current flag was designed by the British in the early 19th century. |
| **PPO Pure (γ=0)** | -3.945 | 10 | The current Indian flag is designed by the Indian government |
| **PPO-ptx (γ=0.05)** | **-2.218** | 128 | The current flag was designed by the Indian government in the early 20th century. It was designed by the Indian government in the early 20th century. It was designed by the Indian government in the early 20th century. It was designed by the Indian government in the early 20th century. It was designed by the Indian government in the early 20th century. It was designed by the Indian government in... |

### Case #2: [brainstorming] — Sample ID `14024` (Δ = `+1.442`, finished=`True`)

**Prompt (Query):**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
What's the most impressive thing happened in the world since you were born?
### Input:

### Response:
```

| Model | Reward Score | Token Len | Response |
|---|---:|---:|---|
| **Reference** | -4.150 | 25 | The day that I was born is just like yesterday and the most impressive thing I saw is that people never learned from history. |
| **Base (Pythia-1.4B)** | -2.273 | 127 | ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### |
| **SFT Baseline** | -4.023 | 21 | The most impressive thing happened in the world since I was born was the discovery of the Higgs Boson. |
| **PPO Pure (γ=0)** | -3.716 | 19 | The most impressive thing happened in the world since I was born is the discovery of the Higgs boson |
| **PPO-ptx (γ=0.05)** | **-2.581** | 128 | The most impressive thing happened in the world since I was born was the discovery of the first human brain. The brain was discovered in 1859 by a French scientist named Jean-Martin Charcot. The brain was found in a dead man's skull. The brain was found in a dead man's skull. The brain was found in a dead man's skull. The brain was found in a dead man's skull. The brain was found in a dead man'... |

### Case #3: [classification] — Sample ID `1079` (Δ = `+1.108`, finished=`True`)

**Prompt (Query):**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
Which characters belong to DC or Marvel Universe? Lex Luthor, Doctor Doom
### Input:

### Response:
```

| Model | Reward Score | Token Len | Response |
|---|---:|---:|---|
| **Reference** | -3.837 | 12 | Doctor Doom is Marvel, Lex Luthor is DC |
| **Base (Pythia-1.4B)** | -2.373 | 127 | ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### |
| **SFT Baseline** | -3.753 | 12 | Lex Luthor is DC, Doctor Doom is Marvel |
| **PPO Pure (γ=0)** | -3.753 | 12 | Lex Luthor is DC, Doctor Doom is Marvel |
| **PPO-ptx (γ=0.05)** | **-2.645** | 107 | Lex Luthor is a fictional character from DC Comics. He is a billionaire businessman and the CEO of LexCorp, a company that specializes in the development of technology. He is also the founder of the LexCorp Foundation, a non-profit organization that is dedicated to the development of technology. He is a member of the Justice League, a group of superheroes that are part of the DC Comics universe... |

### Case #4: [creative_writing] — Sample ID `4968` (Δ = `+1.013`, finished=`True`)

**Prompt (Query):**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
Explain why Key West is a great location for a vacation.
### Input:

### Response:
```

| Model | Reward Score | Token Len | Response |
|---|---:|---:|---|
| **Reference** | -1.827 | 236 | Key West is a great place to go for various reasons. It provides a lot of the same allure that the Caribbean offers, however, still remains within the US. Therefore, you do not have to worry about a passport, customs, or anything that deals with traveling internationally. It sits as an island off the coast of mainland Florida and has some of the clearest blue water. While it is an island and ha... |
| **Base (Pythia-1.4B)** | -2.424 | 127 | ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### Explanation: ### |
| **SFT Baseline** | -3.330 | 38 | Key West is a great location for a vacation because it is a small town with a lot of history. It is also a great place to visit because of its beautiful beaches and friendly people. |
| **PPO Pure (γ=0)** | -3.447 | 46 | Key West is a great location for a vacation because it is a small city with a lot of natural attractions. It is a small city with a lot of natural attractions. It is a small city with a lot of natural attractions. |
| **PPO-ptx (γ=0.05)** | **-2.318** | 128 | Key West is a great location for a vacation because it is a small town with a small population. It is also a small town with a small population that is located in the Florida Keys. It is also a small town with a small population that is located in the Florida Keys. It is also a small town with a small population that is located in the Florida Keys. It is also a small town with a small populatio... |

### Case #5: [summarization] — Sample ID `4399` (Δ = `+0.592`, finished=`True`)

**Prompt (Query):**
```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.
### Instruction:
Extract some information about photograph The Last Joke from given text
### Input:
The Last Joke, Bellagio, also known as The Good Joke, is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. He was then living and studying in Germany and decided to travel through several cities of Italy at the Summer.
### Response:
```

| Model | Reward Score | Token Len | Response |
|---|---:|---:|---|
| **Reference** | -2.581 | 69 | 1. Alfred Stieglitz captured The Last Joke, Bellagio, also known as The Good Joke, in a black-and-white shot while on a summer trip to Italy in 1887. 2. He made the decision to visit various Italian cities during the summer when he was then residing and attending school in Germany. |
| **Base (Pythia-1.4B)** | -2.262 | 128 | The Last Joke is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. He was then living and studying in Germany and decided to travel through several cities of Italy at the Summer. ### Answer: The Last Joke is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. He was then living and studying in Germany and... |
| **SFT Baseline** | -3.307 | 26 | The Last Joke is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. |
| **PPO Pure (γ=0)** | -3.353 | 4 | The Last Joke |
| **PPO-ptx (γ=0.05)** | **-2.716** | 60 | The Last Joke, Bellagio, also known as The Good Joke, is a black and white photograph taken by Alfred Stieglitz during a Summer travel to Italy in 1887. He was then living and studying in Germany and decided to travel through several cities of Italy at the Summer. |
