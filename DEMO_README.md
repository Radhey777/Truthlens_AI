# TruthLens AI — Demo kaise chalayein

## 1. Pehli baar (ek hi baar karna hai, ~10–15 min)
1. Laptop par **Python 3.10 – 3.12** install hona chahiye (python.org). Windows mein install karte waqt **"Add Python to PATH"** tick karna.
2. `truthlens` folder kholo.
3. **Windows:** `run_demo.bat` par double-click karo. **Mac/Linux:** terminal mein `./run_demo.sh` chalao.
4. Pehli baar packages install honge aur search model (~0.5 GB) download hoga. Iske liye internet chahiye.
5. Browser apne aap khulega: `http://127.0.0.1:7860`

Agli baar se bas `run_demo.bat` double-click karo. App ~1 minute mein khul jayega.

## 2. Demo kaise dikhayein
1. **"Post text / claim"** box mein koi news ya claim likho. English, Hindi ya Hinglish, teeno chalenge.
2. Date pata ho to "Post date" bhi daal do (optional).
3. **Verify** dabao.
4. Screen par ye dikhega:
   - **Verdict:** REAL (Supported) / FAKE (Contradicted) / MISLEADING / CAN'T VERIFY
   - **Evidence cards:** kaunsa fact-check ya web page mila, kab ka hai, aur link
   - **Explanation:** verdict kyun diya
   - **Context & diagnostics → `matched_factcheck`:** agar ye claim pehle kisi fact-checker ne check kiya hai, to uska verdict aur similarity score

### Ye kaise kaam karta hai (RAG)
```
News text → language detect (EN/HI/Hinglish) → claim nikalna
         → RETRIEVAL: 17,600 pehle se fact-check hue claims (BM25 + multilingual-E5 search)
                      + live web search + Google Fact Check API (key ho to)
         → matching fact-check mila?  haan → uska verdict (FALSE / TRUE / MISLEADING)
                                      nahi → claim verifier model (XLM-R) evidence padh kar decide karta hai
         → kuch relevant nahi mila → "CAN'T VERIFY" (galat guess nahi karta)
```

### Demo ke liye ache examples
- `Photo shows Air India flight AI 315 from Hong Kong on fire after landing in New Delhi` → MISLEADING (WebQoof fact-check)
- `First image of the terrorist opening fire on tourists in Pahalgam, 22 April 2025` → MISLEADING / FAKE (BOOM fact-check)
- `Delhi earthquake ka video aaj subah 17 February 2025` → MISLEADING (Factly fact-check)
- Koi bhi aisi baat jiska fact-check kahin nahi hai → CAN'T VERIFY (ye dikhata hai ki system guess nahi karta)

**Note:** system sirf utna hi bata sakta hai jitna evidence milta hai. Bilkul nayi khabar, jiska fact-check abhi tak kahin nahi hua, us par "Can't verify" aana sahi behaviour hai.

## 3. Photo aur video baad mein kaise jodein
App mein **Image** aur **Video** upload ke box pehle se hain. Model file `models/` folder mein daalo, app apne aap use karne lagega. Code badalne ki zarurat nahi (details `models/README.md` mein hain):

| Kya jodna hai | File | Kahan se milegi |
|---|---|---|
| Text model (XLM-R) | `models/text_verifier/` folder | Kaggle text notebook → `text_verifier_model.zip` unzip karo |
| AI-generated photo detector | `models/aigen_head.pt` | `scripts/train_aigen.py` (Kaggle, GenImage) |
| Deepfake video detector | `models/video_deepfake.pt` | `scripts/train_video.py` (Kaggle, SDFVD / Celeb-DF) |

File daalne ke baad app band karke dobara chalao. Kaunse modules abhi load nahi hue, wo "Context & diagnostics → warnings" mein dikhta hai.

## 4. Optional extras
- **Google Fact Check API key:** live fact-checks ke liye (Alt News, BOOM, Factly…). Free key banao, phir app chalane se pehle set karo:
  Windows: `set GOOGLE_FACTCHECK_API_KEY=your_key` · Mac/Linux: `export GOOGLE_FACTCHECK_API_KEY=your_key`
- **Ollama** (open-source LLM): install karke `ollama pull qwen2.5:7b-instruct-q4_K_M` chalao. Isse claim nikalna aur explanation behtar ho jaata hai. Iske bina bhi app chalta hai.

## Problem aaye to
- `python not found` → Python install karo aur "Add to PATH" tick karo.
- Port busy → `python app\app.py --config configs\demo.yaml --port 7861`
- Pehli baar bahut slow lage → model download ho raha hai, internet check karo.
