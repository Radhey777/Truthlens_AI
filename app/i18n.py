"""All user-facing strings of the TruthLens web app, per interface language.

Rule: everything the interface itself says comes from here, so a selected language is never
mixed with another. (Evidence text is shown in the language the source was published in.)
"""
from __future__ import annotations

LANGS = {"English": "en", "हिन्दी": "hi", "বাংলা": "bn", "தமிழ்": "ta", "मराठी": "mr"}

T: dict[str, dict] = {
    "en": {
        "brand_sub": "Multilingual misinformation verification",
        "nav_verify": "Verify", "nav_how": "How it works", "nav_about": "About",
        "lang_label": "Language",
        "hero_title": "Check before you share.",
        "hero_text": "Paste a news headline or social-media post. TruthLens searches 17,600+ verified fact-checks, "
                     "reads the evidence and tells you whether the claim is real, fake or misleading — with sources.",
        "badges": ["Evidence-based (RAG)", "5 Indian languages", "Open-source AI", "Explains every verdict"],
        "input_title": "What do you want to check?",
        "text_label": "News or post text",
        "text_ph": "Paste the message, headline or claim here…",
        "date_label": "Date of the post (optional)",
        "date_ph": "YYYY-MM-DD",
        "media_title": "Attach a photo or video (optional)",
        "tab_img": "Photo", "tab_vid": "Video",
        "img_hint": "Drag a photo here or click to choose one",
        "vid_hint": "Drag a video here or click to choose one",
        "media_note": "Photo and video analysis modules are being trained; the verdict currently uses the text.",
        "verify": "Verify now", "clear": "Clear",
        "examples": "Try an example",
        "result_title": "Result",
        "placeholder": "Your result will appear here. Enter a claim and press “Verify now”.",
        "conf": "Confidence",
        "match": "This claim has been fact-checked before",
        "match_by": "Checked by", "on": "on", "similarity": "Match",
        "why": "Why this verdict?",
        "evidence": "Evidence found",
        "noev": "No relevant evidence was found.",
        "scores": "Detailed scores",
        "detected": "Detected language", "claim": "Claim analysed",
        "origin": {"kb": "Fact-check database", "factcheck_api": "Google Fact Check", "web": "Web"},
        "date_unknown": "Date unknown", "open_source": "Open source",
        "rating": {"false": "False", "misleading": "Misleading", "true": "True", "other": "Unrated"},
        "verdict": {
            "Supported": ("REAL", "The evidence supports this claim."),
            "Contradicted": ("FAKE", "The evidence contradicts this claim."),
            "Misleading": ("MISLEADING", "Real facts or media presented in a false context — wrong date, place or event."),
            "Insufficient Evidence": ("CANNOT VERIFY", "Not enough reliable evidence was found. TruthLens does not guess."),
        },
        "score_names": {"support_prob": "Model: supports", "refute_prob": "Model: refutes", "nei_prob": "Model: not enough info",
                        "ai_generated_prob": "AI-generated photo", "manipulation_prob": "Deepfake video",
                        "date_mismatch": "Date mismatch", "location_mismatch": "Place mismatch", "event_mismatch": "Event mismatch",
                        "source_reliability": "Source reliability", "evidence_quality": "Evidence relevance",
                        "factcheck_refute": "Fact-check says false", "n_evidence": "Evidence items"},
        "how_title": "How TruthLens works",
        "steps": [("Understand", "Detects the language and extracts the claim, date and place."),
                  ("Search", "Finds matching fact-checks and evidence across languages (RAG)."),
                  ("Verify", "A fine-tuned XLM-RoBERTa model reads the evidence and judges the claim."),
                  ("Media check", "Detectors for AI-generated photos and deepfake videos."),
                  ("Explain", "Combines all signals into one verdict and explains it with sources.")],
        "status_title": "System status",
        "modules": {"rag": "Fact-check search", "verifier": "Claim verifier", "aigen": "AI-photo detector", "video": "Deepfake detector"},
        "on_state": "Active", "off_state": "Coming soon",
        "about_title": "About",
        "about_text": "TruthLens AI is a research project on multilingual misinformation and deepfake verification. "
                      "Verdicts are produced automatically and can be wrong — always read the evidence and the original sources.",
        "footer": "TruthLens AI · Research prototype · Verdicts can be wrong — always check the sources.",
        "lang_names": {"en": "English", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "mr": "Marathi", "hinglish": "Hinglish",
                       "gu": "Gujarati", "pa": "Punjabi", "unk": "Unknown"},
        "ex": ["Photo shows Air India flight AI 315 from Hong Kong on fire after landing in New Delhi",
               "First image of the terrorist opening fire on tourists in Pahalgam, 22 April 2025",
               "McDonald’s workers in Denmark have a union. Earn $45,000/year.",
               "My neighbour's cat can speak French"],
    },
    "hi": {
        "brand_sub": "बहुभाषी फ़र्ज़ी ख़बर जाँच",
        "nav_verify": "जाँच", "nav_how": "यह कैसे काम करता है", "nav_about": "परिचय",
        "lang_label": "भाषा",
        "hero_title": "शेयर करने से पहले जाँचें।",
        "hero_text": "कोई ख़बर या सोशल मीडिया पोस्ट डालें। TruthLens 17,600 से अधिक सत्यापित फ़ैक्ट-चेक में खोजता है, "
                     "साक्ष्य पढ़ता है और स्रोतों के साथ बताता है कि दावा सही है, फ़र्ज़ी है या भ्रामक।",
        "badges": ["साक्ष्य-आधारित", "5 भारतीय भाषाएँ", "ओपन-सोर्स एआई", "हर निर्णय की व्याख्या"],
        "input_title": "आप क्या जाँचना चाहते हैं?",
        "text_label": "ख़बर या पोस्ट का टेक्स्ट",
        "text_ph": "संदेश, शीर्षक या दावा यहाँ लिखें…",
        "date_label": "पोस्ट की तारीख़ (वैकल्पिक)",
        "date_ph": "वर्ष-माह-दिन",
        "media_title": "फ़ोटो या वीडियो जोड़ें (वैकल्पिक)",
        "tab_img": "फ़ोटो", "tab_vid": "वीडियो",
        "img_hint": "फ़ोटो यहाँ खींचें या चुनने के लिए क्लिक करें",
        "vid_hint": "वीडियो यहाँ खींचें या चुनने के लिए क्लिक करें",
        "media_note": "फ़ोटो और वीडियो विश्लेषण मॉड्यूल का प्रशिक्षण जारी है; अभी निर्णय टेक्स्ट के आधार पर दिया जाता है।",
        "verify": "अभी जाँचें", "clear": "साफ़ करें",
        "examples": "उदाहरण आज़माएँ",
        "result_title": "परिणाम",
        "placeholder": "आपका परिणाम यहाँ दिखेगा। दावा लिखें और “अभी जाँचें” दबाएँ।",
        "conf": "विश्वास",
        "match": "इस दावे की पहले भी जाँच हो चुकी है",
        "match_by": "जाँचकर्ता", "on": "तारीख़", "similarity": "मिलान",
        "why": "यह निर्णय क्यों?",
        "evidence": "मिले हुए साक्ष्य",
        "noev": "कोई प्रासंगिक साक्ष्य नहीं मिला।",
        "scores": "विस्तृत स्कोर",
        "detected": "पहचानी गई भाषा", "claim": "विश्लेषित दावा",
        "origin": {"kb": "फ़ैक्ट-चेक डेटाबेस", "factcheck_api": "गूगल फ़ैक्ट चेक", "web": "वेब"},
        "date_unknown": "तारीख़ अज्ञात", "open_source": "स्रोत खोलें",
        "rating": {"false": "ग़लत", "misleading": "भ्रामक", "true": "सही", "other": "अवर्गीकृत"},
        "verdict": {
            "Supported": ("सही", "साक्ष्य इस दावे का समर्थन करते हैं।"),
            "Contradicted": ("फ़र्ज़ी", "साक्ष्य इस दावे का खंडन करते हैं।"),
            "Misleading": ("भ्रामक", "असली तथ्य या मीडिया, लेकिन ग़लत संदर्भ में — ग़लत तारीख़, जगह या घटना।"),
            "Insufficient Evidence": ("पुष्टि संभव नहीं", "पर्याप्त विश्वसनीय साक्ष्य नहीं मिले। TruthLens अनुमान नहीं लगाता।"),
        },
        "score_names": {"support_prob": "मॉडल: समर्थन", "refute_prob": "मॉडल: खंडन", "nei_prob": "मॉडल: अपर्याप्त जानकारी",
                        "ai_generated_prob": "एआई-निर्मित फ़ोटो", "manipulation_prob": "डीपफ़ेक वीडियो",
                        "date_mismatch": "तारीख़ में अंतर", "location_mismatch": "जगह में अंतर", "event_mismatch": "घटना में अंतर",
                        "source_reliability": "स्रोत की विश्वसनीयता", "evidence_quality": "साक्ष्य की प्रासंगिकता",
                        "factcheck_refute": "फ़ैक्ट-चेक: ग़लत", "n_evidence": "साक्ष्यों की संख्या"},
        "how_title": "TruthLens कैसे काम करता है",
        "steps": [("समझना", "भाषा पहचानता है और दावा, तारीख़ व जगह निकालता है।"),
                  ("खोजना", "सभी भाषाओं में मिलते-जुलते फ़ैक्ट-चेक और साक्ष्य खोजता है।"),
                  ("जाँचना", "प्रशिक्षित मॉडल साक्ष्य पढ़कर दावे को परखता है।"),
                  ("मीडिया जाँच", "एआई-निर्मित फ़ोटो और डीपफ़ेक वीडियो के डिटेक्टर।"),
                  ("व्याख्या", "सभी संकेतों को मिलाकर एक निर्णय देता है और स्रोतों सहित समझाता है।")],
        "status_title": "सिस्टम स्थिति",
        "modules": {"rag": "फ़ैक्ट-चेक खोज", "verifier": "दावा सत्यापक", "aigen": "एआई-फ़ोटो डिटेक्टर", "video": "डीपफ़ेक डिटेक्टर"},
        "on_state": "सक्रिय", "off_state": "जल्द आ रहा है",
        "about_title": "परिचय",
        "about_text": "TruthLens AI बहुभाषी ग़लत सूचना और डीपफ़ेक सत्यापन पर एक शोध परियोजना है। "
                      "निर्णय स्वचालित रूप से बनते हैं और ग़लत भी हो सकते हैं — हमेशा साक्ष्य और मूल स्रोत पढ़ें।",
        "footer": "TruthLens AI · शोध प्रोटोटाइप · निर्णय ग़लत हो सकते हैं — हमेशा स्रोत जाँचें।",
        "lang_names": {"en": "अंग्रेज़ी", "hi": "हिन्दी", "bn": "बांग्ला", "ta": "तमिल", "mr": "मराठी", "hinglish": "हिंग्लिश",
                       "gu": "गुजराती", "pa": "पंजाबी", "unk": "अज्ञात"},
        "ex": ["राहुल गांधी के काफिले को रास्ता देने के लिए एम्बुलेंस को रोका गया",
               "ट्रेनों में मोदी सरकार का गुणगान गाने के लिए भर्ती होंगे तीन हजार भिखारी।",
               "सुशांत सिंह राजपूत का आखिरी वीडियो",
               "मेरी बिल्ली फ़्रेंच बोल सकती है"],
    },
    "bn": {
        "brand_sub": "বহুভাষিক ভুয়া খবর যাচাই",
        "nav_verify": "যাচাই", "nav_how": "কীভাবে কাজ করে", "nav_about": "পরিচিতি",
        "lang_label": "ভাষা",
        "hero_title": "শেয়ার করার আগে যাচাই করুন।",
        "hero_text": "কোনো খবর বা সোশ্যাল মিডিয়া পোস্ট দিন। TruthLens ১৭,৬০০-এর বেশি যাচাই-করা ফ্যাক্ট-চেকে খোঁজে, "
                     "প্রমাণ পড়ে এবং উৎসসহ জানায় দাবিটি সত্য, ভুয়া না বিভ্রান্তিকর।",
        "badges": ["প্রমাণভিত্তিক", "৫টি ভারতীয় ভাষা", "ওপেন-সোর্স এআই", "প্রতিটি রায়ের ব্যাখ্যা"],
        "input_title": "আপনি কী যাচাই করতে চান?",
        "text_label": "খবর বা পোস্টের লেখা",
        "text_ph": "বার্তা, শিরোনাম বা দাবি এখানে লিখুন…",
        "date_label": "পোস্টের তারিখ (ঐচ্ছিক)",
        "date_ph": "বছর-মাস-দিন",
        "media_title": "ছবি বা ভিডিও যোগ করুন (ঐচ্ছিক)",
        "tab_img": "ছবি", "tab_vid": "ভিডিও",
        "img_hint": "ছবি এখানে টেনে আনুন বা বেছে নিতে ক্লিক করুন",
        "vid_hint": "ভিডিও এখানে টেনে আনুন বা বেছে নিতে ক্লিক করুন",
        "media_note": "ছবি ও ভিডিও বিশ্লেষণ মডিউলের প্রশিক্ষণ চলছে; এখন রায় লেখার ভিত্তিতে দেওয়া হয়।",
        "verify": "এখনই যাচাই করুন", "clear": "মুছুন",
        "examples": "উদাহরণ চেষ্টা করুন",
        "result_title": "ফলাফল",
        "placeholder": "আপনার ফলাফল এখানে দেখা যাবে। দাবি লিখে “এখনই যাচাই করুন” চাপুন।",
        "conf": "আস্থা",
        "match": "এই দাবিটি আগেও যাচাই করা হয়েছে",
        "match_by": "যাচাইকারী", "on": "তারিখ", "similarity": "মিল",
        "why": "এই রায় কেন?",
        "evidence": "পাওয়া প্রমাণ",
        "noev": "কোনো প্রাসঙ্গিক প্রমাণ পাওয়া যায়নি।",
        "scores": "বিস্তারিত স্কোর",
        "detected": "শনাক্ত ভাষা", "claim": "বিশ্লেষিত দাবি",
        "origin": {"kb": "ফ্যাক্ট-চেক ডেটাবেস", "factcheck_api": "গুগল ফ্যাক্ট চেক", "web": "ওয়েব"},
        "date_unknown": "তারিখ অজানা", "open_source": "উৎস খুলুন",
        "rating": {"false": "মিথ্যা", "misleading": "বিভ্রান্তিকর", "true": "সত্য", "other": "অশ্রেণীভুক্ত"},
        "verdict": {
            "Supported": ("সত্য", "প্রমাণ এই দাবিকে সমর্থন করে।"),
            "Contradicted": ("ভুয়া", "প্রমাণ এই দাবির বিরোধিতা করে।"),
            "Misleading": ("বিভ্রান্তিকর", "আসল তথ্য বা মিডিয়া, কিন্তু ভুল প্রেক্ষাপটে — ভুল তারিখ, স্থান বা ঘটনা।"),
            "Insufficient Evidence": ("যাচাই করা যায়নি", "যথেষ্ট নির্ভরযোগ্য প্রমাণ পাওয়া যায়নি। TruthLens অনুমান করে না।"),
        },
        "score_names": {"support_prob": "মডেল: সমর্থন", "refute_prob": "মডেল: খণ্ডন", "nei_prob": "মডেল: অপর্যাপ্ত তথ্য",
                        "ai_generated_prob": "এআই-তৈরি ছবি", "manipulation_prob": "ডিপফেক ভিডিও",
                        "date_mismatch": "তারিখের অমিল", "location_mismatch": "স্থানের অমিল", "event_mismatch": "ঘটনার অমিল",
                        "source_reliability": "উৎসের নির্ভরযোগ্যতা", "evidence_quality": "প্রমাণের প্রাসঙ্গিকতা",
                        "factcheck_refute": "ফ্যাক্ট-চেক: মিথ্যা", "n_evidence": "প্রমাণের সংখ্যা"},
        "how_title": "TruthLens কীভাবে কাজ করে",
        "steps": [("বোঝা", "ভাষা শনাক্ত করে এবং দাবি, তারিখ ও স্থান বের করে।"),
                  ("খোঁজা", "সব ভাষায় মিলে যাওয়া ফ্যাক্ট-চেক ও প্রমাণ খোঁজে।"),
                  ("যাচাই", "প্রশিক্ষিত মডেল প্রমাণ পড়ে দাবি বিচার করে।"),
                  ("মিডিয়া যাচাই", "এআই-তৈরি ছবি ও ডিপফেক ভিডিওর ডিটেক্টর।"),
                  ("ব্যাখ্যা", "সব সংকেত মিলিয়ে একটি রায় দেয় এবং উৎসসহ ব্যাখ্যা করে।")],
        "status_title": "সিস্টেমের অবস্থা",
        "modules": {"rag": "ফ্যাক্ট-চেক খোঁজ", "verifier": "দাবি যাচাইকারী", "aigen": "এআই-ছবি ডিটেক্টর", "video": "ডিপফেক ডিটেক্টর"},
        "on_state": "সক্রিয়", "off_state": "শীঘ্রই আসছে",
        "about_title": "পরিচিতি",
        "about_text": "TruthLens AI বহুভাষিক ভুল তথ্য ও ডিপফেক যাচাই নিয়ে একটি গবেষণা প্রকল্প। "
                      "রায় স্বয়ংক্রিয়ভাবে তৈরি হয় এবং ভুল হতে পারে — সবসময় প্রমাণ ও মূল উৎস পড়ুন।",
        "footer": "TruthLens AI · গবেষণা প্রোটোটাইপ · রায় ভুল হতে পারে — সবসময় উৎস যাচাই করুন।",
        "lang_names": {"en": "ইংরেজি", "hi": "হিন্দি", "bn": "বাংলা", "ta": "তামিল", "mr": "মারাঠি", "hinglish": "হিংলিশ",
                       "gu": "গুজরাটি", "pa": "পাঞ্জাবি", "unk": "অজানা"},
        "ex": ["গৃহবধূরা ২০,০০০ টাকা করে পাবেন, ঘোষণা কেন্দ্রীয় সরকারের",
               "এই জ্বলন্ত মসজিদটি কাশ্মীরের",
               "এটি ভারতে এক মুসলিম মহিলাকে নির্মমভাবে মারধরের ভিডিও",
               "আমার বিড়াল ফরাসি ভাষায় কথা বলতে পারে"],
    },
    "ta": {
        "brand_sub": "பன்மொழி போலிச் செய்தி சரிபார்ப்பு",
        "nav_verify": "சரிபார்", "nav_how": "எப்படி செயல்படுகிறது", "nav_about": "அறிமுகம்",
        "lang_label": "மொழி",
        "hero_title": "பகிர்வதற்கு முன் சரிபாருங்கள்.",
        "hero_text": "ஒரு செய்தியையோ சமூக ஊடகப் பதிவையோ இடுங்கள். TruthLens 17,600-க்கும் மேற்பட்ட சரிபார்க்கப்பட்ட "
                     "உண்மை சோதனைகளில் தேடி, ஆதாரங்களைப் படித்து, கூற்று உண்மையா, போலியா, தவறாக வழிநடத்துகிறதா என்பதை ஆதாரங்களுடன் கூறும்.",
        "badges": ["ஆதார அடிப்படை", "5 இந்திய மொழிகள்", "திறந்த மூல செயற்கை நுண்ணறிவு", "ஒவ்வொரு தீர்ப்புக்கும் விளக்கம்"],
        "input_title": "எதைச் சரிபார்க்க விரும்புகிறீர்கள்?",
        "text_label": "செய்தி அல்லது பதிவின் உரை",
        "text_ph": "செய்தி, தலைப்பு அல்லது கூற்றை இங்கே இடுங்கள்…",
        "date_label": "பதிவின் தேதி (விருப்பம்)",
        "date_ph": "ஆண்டு-மாதம்-நாள்",
        "media_title": "படம் அல்லது வீடியோவைச் சேர்க்கவும் (விருப்பம்)",
        "tab_img": "படம்", "tab_vid": "வீடியோ",
        "img_hint": "படத்தை இங்கே இழுத்து விடுங்கள் அல்லது தேர்வு செய்ய கிளிக் செய்யுங்கள்",
        "vid_hint": "வீடியோவை இங்கே இழுத்து விடுங்கள் அல்லது தேர்வு செய்ய கிளிக் செய்யுங்கள்",
        "media_note": "படம் மற்றும் வீடியோ பகுப்பாய்வு தொகுதிகள் பயிற்சியில் உள்ளன; தற்போது தீர்ப்பு உரையின் அடிப்படையில் வழங்கப்படுகிறது.",
        "verify": "இப்போது சரிபார்", "clear": "அழி",
        "examples": "எடுத்துக்காட்டுகளை முயற்சிக்கவும்",
        "result_title": "முடிவு",
        "placeholder": "உங்கள் முடிவு இங்கே தோன்றும். கூற்றை இட்டு “இப்போது சரிபார்” அழுத்தவும்.",
        "conf": "நம்பகத்தன்மை",
        "match": "இந்தக் கூற்று முன்பே சரிபார்க்கப்பட்டது",
        "match_by": "சரிபார்த்தவர்", "on": "தேதி", "similarity": "பொருத்தம்",
        "why": "ஏன் இந்தத் தீர்ப்பு?",
        "evidence": "கிடைத்த ஆதாரங்கள்",
        "noev": "தொடர்புடைய ஆதாரம் எதுவும் கிடைக்கவில்லை.",
        "scores": "விரிவான மதிப்பெண்கள்",
        "detected": "கண்டறியப்பட்ட மொழி", "claim": "பகுப்பாய்வு செய்த கூற்று",
        "origin": {"kb": "உண்மை சோதனை தரவுத்தளம்", "factcheck_api": "கூகுள் உண்மை சோதனை", "web": "இணையம்"},
        "date_unknown": "தேதி தெரியவில்லை", "open_source": "மூலத்தைத் திற",
        "rating": {"false": "பொய்", "misleading": "தவறாக வழிநடத்துவது", "true": "உண்மை", "other": "மதிப்பிடப்படாதது"},
        "verdict": {
            "Supported": ("உண்மை", "ஆதாரங்கள் இந்தக் கூற்றை ஆதரிக்கின்றன."),
            "Contradicted": ("போலி", "ஆதாரங்கள் இந்தக் கூற்றை மறுக்கின்றன."),
            "Misleading": ("தவறாக வழிநடத்துவது", "உண்மையான தகவல் அல்லது ஊடகம், ஆனால் தவறான சூழலில் — தவறான தேதி, இடம் அல்லது நிகழ்வு."),
            "Insufficient Evidence": ("சரிபார்க்க இயலவில்லை", "போதுமான நம்பகமான ஆதாரம் கிடைக்கவில்லை. TruthLens ஊகிக்காது."),
        },
        "score_names": {"support_prob": "மாதிரி: ஆதரவு", "refute_prob": "மாதிரி: மறுப்பு", "nei_prob": "மாதிரி: போதிய தகவல் இல்லை",
                        "ai_generated_prob": "செயற்கை நுண்ணறிவு உருவாக்கிய படம்", "manipulation_prob": "டீப்ஃபேக் வீடியோ",
                        "date_mismatch": "தேதி முரண்பாடு", "location_mismatch": "இட முரண்பாடு", "event_mismatch": "நிகழ்வு முரண்பாடு",
                        "source_reliability": "மூலத்தின் நம்பகத்தன்மை", "evidence_quality": "ஆதாரத்தின் பொருத்தம்",
                        "factcheck_refute": "உண்மை சோதனை: பொய்", "n_evidence": "ஆதாரங்களின் எண்ணிக்கை"},
        "how_title": "TruthLens எப்படி செயல்படுகிறது",
        "steps": [("புரிதல்", "மொழியைக் கண்டறிந்து கூற்று, தேதி, இடத்தைப் பிரித்தெடுக்கிறது."),
                  ("தேடல்", "அனைத்து மொழிகளிலும் பொருந்தும் உண்மை சோதனைகளையும் ஆதாரங்களையும் தேடுகிறது."),
                  ("சரிபார்ப்பு", "பயிற்சி பெற்ற மாதிரி ஆதாரங்களைப் படித்து கூற்றை மதிப்பிடுகிறது."),
                  ("ஊடகச் சோதனை", "செயற்கை நுண்ணறிவு உருவாக்கிய படங்கள் மற்றும் டீப்ஃபேக் வீடியோக்களுக்கான கண்டறிவான்கள்."),
                  ("விளக்கம்", "அனைத்து சமிக்ஞைகளையும் இணைத்து ஒரு தீர்ப்பை ஆதாரங்களுடன் விளக்குகிறது.")],
        "status_title": "அமைப்பின் நிலை",
        "modules": {"rag": "உண்மை சோதனை தேடல்", "verifier": "கூற்று சரிபார்ப்பான்", "aigen": "செயற்கை நுண்ணறிவுப் படக் கண்டறிவான்", "video": "டீப்ஃபேக் கண்டறிவான்"},
        "on_state": "செயலில்", "off_state": "விரைவில்",
        "about_title": "அறிமுகம்",
        "about_text": "TruthLens AI என்பது பன்மொழி தவறான தகவல் மற்றும் டீப்ஃபேக் சரிபார்ப்பு குறித்த ஆராய்ச்சித் திட்டம். "
                      "தீர்ப்புகள் தானாக உருவாக்கப்படுகின்றன, தவறாகவும் இருக்கலாம் — எப்போதும் ஆதாரங்களையும் மூலங்களையும் படியுங்கள்.",
        "footer": "TruthLens AI · ஆராய்ச்சி முன்மாதிரி · தீர்ப்புகள் தவறாக இருக்கலாம் — எப்போதும் மூலங்களைச் சரிபாருங்கள்.",
        "lang_names": {"en": "ஆங்கிலம்", "hi": "இந்தி", "bn": "வங்காளம்", "ta": "தமிழ்", "mr": "மராத்தி", "hinglish": "ஹிங்லிஷ்",
                       "gu": "குஜராத்தி", "pa": "பஞ்சாபி", "unk": "தெரியவில்லை"},
        "ex": ["பேஸ்புக் டிஜிட்டல் உள்நுழைவு குறியீடுகளை ஹேக்கர்கள் திருடியதால் 5 கோடி கணக்குகள் பாதிப்படைந்துள்ளன.",
               "மங்களூரு விமான நிலையத்தில் வெடிகுண்டு வைத்த ஆர்.எஸ்.எஸ் உறுப்பினர் ஆதித்யராவ் கைது.",
               "படிப்பறிவு அதிகமாக இருக்கும் மாநிலங்களில் பிஜேபி ஒரு சீட்டு கூட வெற்றி பெறவில்லையாம்.",
               "என் பூனை பிரெஞ்சு மொழி பேசும்"],
    },
    "mr": {
        "brand_sub": "बहुभाषिक खोट्या बातम्यांची पडताळणी",
        "nav_verify": "पडताळणी", "nav_how": "हे कसे काम करते", "nav_about": "परिचय",
        "lang_label": "भाषा",
        "hero_title": "शेअर करण्यापूर्वी तपासा.",
        "hero_text": "एखादी बातमी किंवा सोशल मीडिया पोस्ट टाका. TruthLens 17,600 हून अधिक पडताळलेल्या फॅक्ट-चेकमध्ये शोधते, "
                     "पुरावे वाचते आणि स्रोतांसह सांगते की दावा खरा आहे, खोटा आहे की दिशाभूल करणारा.",
        "badges": ["पुराव्यांवर आधारित", "5 भारतीय भाषा", "ओपन-सोर्स एआय", "प्रत्येक निकालाचे स्पष्टीकरण"],
        "input_title": "तुम्हाला काय तपासायचे आहे?",
        "text_label": "बातमी किंवा पोस्टचा मजकूर",
        "text_ph": "संदेश, मथळा किंवा दावा येथे लिहा…",
        "date_label": "पोस्टची तारीख (ऐच्छिक)",
        "date_ph": "वर्ष-महिना-दिवस",
        "media_title": "फोटो किंवा व्हिडिओ जोडा (ऐच्छिक)",
        "tab_img": "फोटो", "tab_vid": "व्हिडिओ",
        "img_hint": "फोटो येथे ओढा किंवा निवडण्यासाठी क्लिक करा",
        "vid_hint": "व्हिडिओ येथे ओढा किंवा निवडण्यासाठी क्लिक करा",
        "media_note": "फोटो आणि व्हिडिओ विश्लेषण मॉड्यूलचे प्रशिक्षण सुरू आहे; सध्या निकाल मजकुराच्या आधारे दिला जातो.",
        "verify": "आता तपासा", "clear": "साफ करा",
        "examples": "उदाहरणे वापरून पहा",
        "result_title": "निकाल",
        "placeholder": "तुमचा निकाल येथे दिसेल. दावा लिहा आणि “आता तपासा” दाबा.",
        "conf": "विश्वास",
        "match": "या दाव्याची आधीही पडताळणी झाली आहे",
        "match_by": "पडताळणी करणारे", "on": "तारीख", "similarity": "साम्य",
        "why": "हा निकाल का?",
        "evidence": "मिळालेले पुरावे",
        "noev": "कोणतेही संबंधित पुरावे मिळाले नाहीत.",
        "scores": "तपशीलवार गुण",
        "detected": "ओळखलेली भाषा", "claim": "विश्लेषित दावा",
        "origin": {"kb": "फॅक्ट-चेक डेटाबेस", "factcheck_api": "गूगल फॅक्ट चेक", "web": "वेब"},
        "date_unknown": "तारीख अज्ञात", "open_source": "स्रोत उघडा",
        "rating": {"false": "खोटे", "misleading": "दिशाभूल करणारे", "true": "खरे", "other": "अवर्गीकृत"},
        "verdict": {
            "Supported": ("खरे", "पुरावे या दाव्याला समर्थन देतात."),
            "Contradicted": ("खोटे", "पुरावे या दाव्याचे खंडन करतात."),
            "Misleading": ("दिशाभूल करणारे", "खरी माहिती किंवा मीडिया, पण चुकीच्या संदर्भात — चुकीची तारीख, ठिकाण किंवा घटना."),
            "Insufficient Evidence": ("पडताळणी शक्य नाही", "पुरेसे विश्वसनीय पुरावे मिळाले नाहीत. TruthLens अंदाज लावत नाही."),
        },
        "score_names": {"support_prob": "मॉडेल: समर्थन", "refute_prob": "मॉडेल: खंडन", "nei_prob": "मॉडेल: अपुरी माहिती",
                        "ai_generated_prob": "एआय-निर्मित फोटो", "manipulation_prob": "डीपफेक व्हिडिओ",
                        "date_mismatch": "तारखेतील फरक", "location_mismatch": "ठिकाणातील फरक", "event_mismatch": "घटनेतील फरक",
                        "source_reliability": "स्रोताची विश्वसनीयता", "evidence_quality": "पुराव्याची प्रासंगिकता",
                        "factcheck_refute": "फॅक्ट-चेक: खोटे", "n_evidence": "पुराव्यांची संख्या"},
        "how_title": "TruthLens कसे काम करते",
        "steps": [("समजणे", "भाषा ओळखते आणि दावा, तारीख व ठिकाण काढते."),
                  ("शोधणे", "सर्व भाषांमध्ये जुळणारे फॅक्ट-चेक आणि पुरावे शोधते."),
                  ("पडताळणे", "प्रशिक्षित मॉडेल पुरावे वाचून दावा तपासते."),
                  ("मीडिया तपासणी", "एआय-निर्मित फोटो आणि डीपफेक व्हिडिओसाठी डिटेक्टर."),
                  ("स्पष्टीकरण", "सर्व संकेत एकत्र करून एक निकाल देते आणि स्रोतांसह समजावते.")],
        "status_title": "प्रणालीची स्थिती",
        "modules": {"rag": "फॅक्ट-चेक शोध", "verifier": "दावा पडताळणी", "aigen": "एआय-फोटो डिटेक्टर", "video": "डीपफेक डिटेक्टर"},
        "on_state": "सक्रिय", "off_state": "लवकरच",
        "about_title": "परिचय",
        "about_text": "TruthLens AI हा बहुभाषिक चुकीची माहिती आणि डीपफेक पडताळणीवरील संशोधन प्रकल्प आहे. "
                      "निकाल आपोआप तयार होतात आणि चुकीचे असू शकतात — नेहमी पुरावे आणि मूळ स्रोत वाचा.",
        "footer": "TruthLens AI · संशोधन प्रोटोटाइप · निकाल चुकीचे असू शकतात — नेहमी स्रोत तपासा.",
        "lang_names": {"en": "इंग्रजी", "hi": "हिंदी", "bn": "बंगाली", "ta": "तमिळ", "mr": "मराठी", "hinglish": "हिंग्लिश",
                       "gu": "गुजराती", "pa": "पंजाबी", "unk": "अज्ञात"},
        "ex": ["पुणे रेल्वे स्टेशनचे खाजगीकरण केल्याने आता प्लॅटफार्म तिकिटासाठी 50 रुपये मोजावे लागत आहेत.",
               "'शारीरिक अंतराचे पालन न करता बसमध्ये चढणा-या लोकांचा व्हिडिओ मुंबईतील आहे'.",
               "व्हायरल व्हिडिओ मुंबई सेंट्रल परिसरात पॅरा मिलिटरी फोर्स दाखल झाल्याचा नाही, वाचा सत्य",
               "माझी मांजर फ्रेंच बोलू शकते"],
    },
}

for _lc, (_a, _b, _c) in {
    'en': ('Checking the claim against verified fact-checks…', 'Please enter a news claim or attach a photo or video.', 'Evidence is shown in the language it was originally published in.'),
    'hi': ('दावे की सत्यापित फ़ैक्ट-चेक से तुलना की जा रही है…', 'कृपया कोई ख़बर लिखें या फ़ोटो/वीडियो जोड़ें।', 'साक्ष्य उसी भाषा में दिखाए गए हैं जिसमें वे मूल रूप से प्रकाशित हुए थे।'),
    'bn': ('দাবিটি যাচাই করা ফ্যাক্ট-চেকের সঙ্গে মিলিয়ে দেখা হচ্ছে…', 'অনুগ্রহ করে একটি খবর লিখুন বা ছবি/ভিডিও যোগ করুন।', 'প্রমাণগুলি যে ভাষায় মূলত প্রকাশিত হয়েছিল সেই ভাষাতেই দেখানো হয়েছে।'),
    'ta': ('கூற்று சரிபார்க்கப்பட்ட உண்மைச் சோதனைகளுடன் ஒப்பிடப்படுகிறது…', 'தயவுசெய்து ஒரு செய்தியை எழுதுங்கள் அல்லது படம்/வீடியோவைச் சேர்க்கவும்.', 'ஆதாரங்கள் முதலில் வெளியிடப்பட்ட மொழியிலேயே காட்டப்படுகின்றன.'),
    'mr': ('दाव्याची सत्यापित फॅक्ट-चेकशी तुलना केली जात आहे…', 'कृपया एखादी बातमी लिहा किंवा फोटो/व्हिडिओ जोडा.', 'पुरावे ज्या भाषेत मूळतः प्रकाशित झाले त्याच भाषेत दाखवले आहेत.'),
}.items():
    T[_lc].update(checking=_a, empty=_b, ev_note=_c)


FC_EXPL = {
    "en": "{src} fact-checked this claim on {date} and rated it “{rating}”. Your text matches that fact-check with {sim}% similarity, so TruthLens gives the same verdict.",
    "hi": "{src} ने {date} को इस दावे की जाँच की थी और इसे “{rating}” पाया। आपका टेक्स्ट उस फ़ैक्ट-चेक से {sim}% मिलता है, इसलिए TruthLens भी यही निर्णय देता है।",
    "bn": "{src} {date} তারিখে এই দাবিটি যাচাই করে একে “{rating}” বলেছে। আপনার লেখা সেই ফ্যাক্ট-চেকের সঙ্গে {sim}% মেলে, তাই TruthLens একই রায় দিয়েছে।",
    "ta": "{src} {date} அன்று இந்தக் கூற்றைச் சரிபார்த்து “{rating}” என மதிப்பிட்டது. நீங்கள் உள்ளிட்ட உரை அந்தச் சரிபார்ப்புடன் {sim}% பொருந்துவதால், TruthLens அதே தீர்ப்பை வழங்குகிறது.",
    "mr": "{src} ने {date} रोजी हा दावा तपासला आणि त्याला “{rating}” ठरवले. तुमचा मजकूर त्या फॅक्ट-चेकशी {sim}% जुळतो, म्हणून TruthLens हाच निकाल देते.",
}
for _lc, _s in FC_EXPL.items():
    T[_lc]["fc_expl"] = _s


WEB_EXPL = {
    "en": "No earlier fact-check matched this claim, so TruthLens searched the internet live and found {n} relevant sources (for example {src}). The AI model read them and concluded:",
    "hi": "इस दावे से मिलता कोई पुराना फ़ैक्ट-चेक नहीं मिला, इसलिए TruthLens ने इंटरनेट पर लाइव खोज की और {n} प्रासंगिक स्रोत पाए (जैसे {src})। मॉडल ने इन्हें पढ़कर यह निष्कर्ष निकाला:",
    "bn": "এই দাবির সঙ্গে মেলে এমন কোনো পুরোনো ফ্যাক্ট-চেক পাওয়া যায়নি, তাই TruthLens ইন্টারনেটে লাইভ খোঁজ করে {n}টি প্রাসঙ্গিক উৎস পেয়েছে (যেমন {src})। মডেল সেগুলি পড়ে এই সিদ্ধান্তে পৌঁছেছে:",
    "ta": "இந்தக் கூற்றுடன் பொருந்தும் பழைய உண்மைச் சரிபார்ப்பு எதுவும் கிடைக்கவில்லை, எனவே TruthLens இணையத்தில் நேரடியாகத் தேடி {n} தொடர்புடைய மூலங்களைக் கண்டறிந்தது (எ.கா. {src}). மாதிரி அவற்றைப் படித்து முடிவு செய்தது:",
    "mr": "या दाव्याशी जुळणारी कोणतीही जुनी फॅक्ट-चेक मिळाली नाही, म्हणून TruthLens ने इंटरनेटवर थेट शोध घेतला आणि {n} संबंधित स्रोत सापडले (उदा. {src}). मॉडेलने ते वाचून हा निष्कर्ष काढला:",
}
for _lc, _s in WEB_EXPL.items():
    T[_lc]["web_expl"] = _s


STEPS = {
    "en": ("Searching 17,600 verified fact-checks…", "No earlier fact-check found — searching the internet live…", "Reading the sources that were found…", "{s} s"),
    "hi": ("17,600 सत्यापित फ़ैक्ट-चेक में खोज की जा रही है…", "कोई पुराना फ़ैक्ट-चेक नहीं मिला — इंटरनेट पर लाइव खोज की जा रही है…", "मिले हुए स्रोत पढ़े जा रहे हैं…", "{s} सेकंड"),
    "bn": ("১৭,৬০০টি যাচাই করা ফ্যাক্ট-চেকে খোঁজা হচ্ছে…", "কোনো পুরোনো ফ্যাক্ট-চেক পাওয়া যায়নি — ইন্টারনেটে লাইভ খোঁজা হচ্ছে…", "পাওয়া উৎসগুলি পড়া হচ্ছে…", "{s} সেকেন্ড"),
    "ta": ("17,600 சரிபார்க்கப்பட்ட உண்மைச் சோதனைகளில் தேடப்படுகிறது…", "பழைய உண்மைச் சோதனை எதுவும் கிடைக்கவில்லை — இணையத்தில் நேரடியாகத் தேடப்படுகிறது…", "கிடைத்த மூலங்கள் படிக்கப்படுகின்றன…", "{s} வினாடி"),
    "mr": ("17,600 सत्यापित फॅक्ट-चेकमध्ये शोध घेतला जात आहे…", "जुनी फॅक्ट-चेक मिळाली नाही — इंटरनेटवर थेट शोध घेतला जात आहे…", "मिळालेले स्रोत वाचले जात आहेत…", "{s} सेकंद"),
}
for _lc, (_a, _b, _c, _d) in STEPS.items():
    T[_lc].update(step_kb=_a, step_web=_b, step_read=_c, step_done=_c, secs=_d)


PHOTO = {
    "en": dict(photo_title="Photo analysis", ai_line="Chance this photo was made by AI: {p}%",
               ai_high="The photo looks AI-generated, so the post is marked fake.", ai_low="The photo looks like a real camera photo.",
               ai_mid="The photo analysis is not certain.",
               ai_note="The detector was trained on Stable Diffusion images; it is less reliable for other AI tools.",
               no_text="No news text was given, so only the photo was analysed.",
               video_note="Photo analysis is active. The video (deepfake) module is still being trained.",
               step_media="Analysing the photo…"),
    "hi": dict(photo_title="फ़ोटो विश्लेषण", ai_line="इस फ़ोटो के एआई से बने होने की संभावना: {p}%",
               ai_high="फ़ोटो एआई से बनी लगती है, इसलिए पोस्ट को फ़र्ज़ी माना गया।", ai_low="फ़ोटो असली कैमरे से ली गई लगती है।",
               ai_mid="फ़ोटो विश्लेषण पक्का नहीं है।",
               ai_note="डिटेक्टर को स्टेबल डिफ़्यूज़न की तस्वीरों पर प्रशिक्षित किया गया है; दूसरे एआई टूल की तस्वीरों पर यह कम भरोसेमंद है।",
               no_text="कोई ख़बर का टेक्स्ट नहीं दिया गया, इसलिए केवल फ़ोटो की जाँच की गई।",
               video_note="फ़ोटो विश्लेषण सक्रिय है। वीडियो (डीपफ़ेक) मॉड्यूल का प्रशिक्षण अभी जारी है।",
               step_media="फ़ोटो का विश्लेषण किया जा रहा है…"),
    "bn": dict(photo_title="ছবি বিশ্লেষণ", ai_line="এই ছবিটি এআই দিয়ে তৈরি হওয়ার সম্ভাবনা: {p}%",
               ai_high="ছবিটি এআই দিয়ে তৈরি বলে মনে হচ্ছে, তাই পোস্টটিকে ভুয়া ধরা হয়েছে।", ai_low="ছবিটি আসল ক্যামেরায় তোলা বলে মনে হচ্ছে।",
               ai_mid="ছবি বিশ্লেষণ নিশ্চিত নয়।",
               ai_note="ডিটেক্টরটি স্টেবল ডিফিউশনের ছবিতে প্রশিক্ষিত; অন্য এআই টুলের ছবিতে এটি কম নির্ভরযোগ্য।",
               no_text="কোনো খবরের লেখা দেওয়া হয়নি, তাই শুধু ছবিটি পরীক্ষা করা হয়েছে।",
               video_note="ছবি বিশ্লেষণ চালু আছে। ভিডিও (ডিপফেক) মডিউলের প্রশিক্ষণ এখনও চলছে।",
               step_media="ছবি বিশ্লেষণ করা হচ্ছে…"),
    "ta": dict(photo_title="படப் பகுப்பாய்வு", ai_line="இந்தப் படம் செயற்கை நுண்ணறிவால் உருவாக்கப்பட்டதற்கான வாய்ப்பு: {p}%",
               ai_high="படம் செயற்கை நுண்ணறிவால் உருவாக்கப்பட்டதாகத் தெரிகிறது, எனவே பதிவு போலி எனக் குறிக்கப்பட்டது.",
               ai_low="படம் உண்மையான கேமராவில் எடுக்கப்பட்டதாகத் தெரிகிறது.", ai_mid="படப் பகுப்பாய்வு உறுதியாக இல்லை.",
               ai_note="இந்தக் கண்டறிவான் ஸ்டேபிள் டிஃப்யூஷன் படங்களில் பயிற்சி பெற்றது; பிற கருவிகளின் படங்களில் குறைந்த நம்பகத்தன்மை கொண்டது.",
               no_text="செய்தி உரை எதுவும் கொடுக்கப்படவில்லை, எனவே படம் மட்டும் சரிபார்க்கப்பட்டது.",
               video_note="படப் பகுப்பாய்வு செயலில் உள்ளது. வீடியோ (டீப்ஃபேக்) தொகுதியின் பயிற்சி இன்னும் நடைபெறுகிறது.",
               step_media="படம் பகுப்பாய்வு செய்யப்படுகிறது…"),
    "mr": dict(photo_title="फोटो विश्लेषण", ai_line="हा फोटो एआयने तयार केलेला असण्याची शक्यता: {p}%",
               ai_high="फोटो एआयने तयार केलेला वाटतो, म्हणून पोस्ट खोटी ठरवली आहे.", ai_low="फोटो खऱ्या कॅमेऱ्याने काढलेला वाटतो.",
               ai_mid="फोटो विश्लेषण निश्चित नाही.",
               ai_note="डिटेक्टर स्टेबल डिफ्यूजनच्या फोटोंवर प्रशिक्षित आहे; इतर एआय साधनांच्या फोटोंवर तो कमी विश्वसनीय आहे.",
               no_text="बातमीचा मजकूर दिला नाही, म्हणून फक्त फोटो तपासला.",
               video_note="फोटो विश्लेषण सक्रिय आहे. व्हिडिओ (डीपफेक) मॉड्यूलचे प्रशिक्षण अजून सुरू आहे.",
               step_media="फोटोचे विश्लेषण केले जात आहे…"),
}
for _lc, _d in PHOTO.items():
    T[_lc].update(_d)


# The photo detector is advisory in the demo: it was trained on Stable Diffusion vs ImageNet photos and gives false
# positives on real news photos and screenshots, so it is shown with a warning and does not decide the verdict.
PHOTO_ADVISORY = {
    "en": ("Photo analysis (experimental)", "The photo shows signs of AI generation.",
           "Experimental: trained on Stable Diffusion images and ImageNet photos. It can be wrong on news photos, screenshots and images from other AI tools, so it does not change the verdict."),
    "hi": ("फ़ोटो विश्लेषण (प्रायोगिक)", "फ़ोटो में एआई से बने होने के संकेत हैं।",
           "प्रायोगिक: स्टेबल डिफ़्यूज़न और इमेजनेट की तस्वीरों पर प्रशिक्षित। यह न्यूज़ फ़ोटो, स्क्रीनशॉट और दूसरे एआई टूल की तस्वीरों पर ग़लत हो सकता है, इसलिए यह निर्णय नहीं बदलता।"),
    "bn": ("ছবি বিশ্লেষণ (পরীক্ষামূলক)", "ছবিতে এআই দিয়ে তৈরি হওয়ার লক্ষণ আছে।",
           "পরীক্ষামূলক: স্টেবল ডিফিউশন ও ইমেজনেটের ছবিতে প্রশিক্ষিত। সংবাদের ছবি, স্ক্রিনশট ও অন্য এআই টুলের ছবিতে এটি ভুল হতে পারে, তাই এটি রায় বদলায় না।"),
    "ta": ("படப் பகுப்பாய்வு (சோதனை நிலை)", "படத்தில் செயற்கை நுண்ணறிவால் உருவாக்கப்பட்டதற்கான அறிகுறிகள் உள்ளன.",
           "சோதனை நிலை: ஸ்டேபிள் டிஃப்யூஷன் மற்றும் இமேஜ்நெட் படங்களில் பயிற்சி பெற்றது. செய்திப் படங்கள், திரைப்பிடிப்புகள் மற்றும் பிற கருவிகளின் படங்களில் தவறாக இருக்கலாம், எனவே இது தீர்ப்பை மாற்றாது."),
    "mr": ("फोटो विश्लेषण (प्रायोगिक)", "फोटोमध्ये एआयने तयार केल्याची चिन्हे आहेत.",
           "प्रायोगिक: स्टेबल डिफ्यूजन आणि इमेजनेटच्या फोटोंवर प्रशिक्षित. बातम्यांचे फोटो, स्क्रीनशॉट आणि इतर एआय साधनांच्या फोटोंवर हे चुकीचे असू शकते, म्हणून हे निकाल बदलत नाही."),
}
for _lc, (_a, _b, _c) in PHOTO_ADVISORY.items():
    T[_lc].update(photo_title=_a, ai_high=_b, ai_note=_c)


# Two-stage result: the text news is judged first; the attached image is reported separately.
TWO_STAGE = {
    "en": ("Text news", "Image", "Likely FAKE (AI-generated)", "Looks REAL", "Uncertain", "Not checked: the text news is already fake",
           "The text news is REAL, but the attached image appears to be AI-generated (FAKE).",
           "The text news is REAL and the attached image also looks REAL.",
           "The text news is REAL; the attached image could not be judged with certainty.",
           "The text news is FAKE, so the post is declared FAKE. The image check was not needed.",
           "Text news: {t}. Image: {i}."),
    "hi": ("ख़बर (टेक्स्ट)", "फ़ोटो", "संभवतः फ़र्ज़ी (एआई से बनी)", "असली लगती है", "पक्का नहीं", "जाँच नहीं की गई: टेक्स्ट ख़बर पहले ही फ़र्ज़ी है",
           "टेक्स्ट वाली ख़बर सही है, लेकिन साथ दी गई फ़ोटो एआई से बनी (फ़र्ज़ी) लगती है।",
           "टेक्स्ट वाली ख़बर सही है और साथ दी गई फ़ोटो भी असली लगती है।",
           "टेक्स्ट वाली ख़बर सही है; साथ दी गई फ़ोटो के बारे में पक्का नहीं कहा जा सकता।",
           "टेक्स्ट वाली ख़बर फ़र्ज़ी है, इसलिए पोस्ट को फ़र्ज़ी घोषित किया गया। फ़ोटो की जाँच की ज़रूरत नहीं पड़ी।",
           "टेक्स्ट ख़बर: {t}। फ़ोटो: {i}।"),
    "bn": ("খবর (লেখা)", "ছবি", "সম্ভবত ভুয়া (এআই দিয়ে তৈরি)", "আসল বলে মনে হচ্ছে", "নিশ্চিত নয়", "পরীক্ষা করা হয়নি: লেখার খবরটি আগেই ভুয়া",
           "লেখার খবরটি সত্য, কিন্তু সঙ্গের ছবিটি এআই দিয়ে তৈরি (ভুয়া) বলে মনে হচ্ছে।",
           "লেখার খবরটি সত্য এবং সঙ্গের ছবিটিও আসল বলে মনে হচ্ছে।",
           "লেখার খবরটি সত্য; সঙ্গের ছবিটি সম্পর্কে নিশ্চিতভাবে বলা যাচ্ছে না।",
           "লেখার খবরটি ভুয়া, তাই পোস্টটিকে ভুয়া ঘোষণা করা হয়েছে। ছবি পরীক্ষার প্রয়োজন হয়নি।",
           "লেখার খবর: {t}। ছবি: {i}।"),
    "ta": ("செய்தி (உரை)", "படம்", "போலியாக இருக்கலாம் (செயற்கை நுண்ணறிவால் உருவாக்கப்பட்டது)", "உண்மையானதாகத் தெரிகிறது", "உறுதியில்லை",
           "சரிபார்க்கப்படவில்லை: உரைச் செய்தி ஏற்கெனவே போலி",
           "உரைச் செய்தி உண்மை, ஆனால் இணைக்கப்பட்ட படம் செயற்கை நுண்ணறிவால் உருவாக்கப்பட்டதாக (போலி) தெரிகிறது.",
           "உரைச் செய்தி உண்மை, இணைக்கப்பட்ட படமும் உண்மையானதாகத் தெரிகிறது.",
           "உரைச் செய்தி உண்மை; இணைக்கப்பட்ட படம் பற்றி உறுதியாகச் சொல்ல முடியவில்லை.",
           "உரைச் செய்தி போலி, எனவே பதிவு போலி என அறிவிக்கப்பட்டது. படச் சரிபார்ப்பு தேவைப்படவில்லை.",
           "உரைச் செய்தி: {t}. படம்: {i}."),
    "mr": ("बातमी (मजकूर)", "फोटो", "बहुधा खोटा (एआयने तयार केलेला)", "खरा वाटतो", "निश्चित नाही", "तपासला नाही: मजकुरातील बातमी आधीच खोटी आहे",
           "मजकुरातील बातमी खरी आहे, पण सोबतचा फोटो एआयने तयार केलेला (खोटा) वाटतो.",
           "मजकुरातील बातमी खरी आहे आणि सोबतचा फोटोही खरा वाटतो.",
           "मजकुरातील बातमी खरी आहे; सोबतच्या फोटोबद्दल निश्चितपणे सांगता येत नाही.",
           "मजकुरातील बातमी खोटी आहे, म्हणून पोस्ट खोटी जाहीर केली आहे. फोटो तपासण्याची गरज पडली नाही.",
           "मजकुरातील बातमी: {t}. फोटो: {i}."),
}
_K2 = ("text_news", "image_lbl", "img_fake", "img_real", "img_unsure", "img_skipped",
       "sum_real_fake", "sum_real_real", "sum_real_unsure", "sum_fake", "sum_other")
for _lc, _v in TWO_STAGE.items():
    T[_lc].update(dict(zip(_K2, _v)))


OCR = {
    "en": ("Reading the text in the photo…", "Headline read from the photo",
           "Not checked: this is a screenshot of a news post, and the photo detector does not work on screenshots.",
           "The news in the screenshot is {t}."),
    "hi": ("फ़ोटो में लिखा टेक्स्ट पढ़ा जा रहा है…", "फ़ोटो से पढ़ी गई हेडलाइन",
           "जाँच नहीं की गई: यह किसी ख़बर का स्क्रीनशॉट है, और फ़ोटो डिटेक्टर स्क्रीनशॉट पर काम नहीं करता।",
           "स्क्रीनशॉट वाली ख़बर: {t}।"),
    "bn": ("ছবির লেখা পড়া হচ্ছে…", "ছবি থেকে পড়া শিরোনাম",
           "পরীক্ষা করা হয়নি: এটি একটি খবরের স্ক্রিনশট, আর ছবি ডিটেক্টর স্ক্রিনশটে কাজ করে না।",
           "স্ক্রিনশটের খবরটি: {t}।"),
    "ta": ("படத்தில் உள்ள உரை படிக்கப்படுகிறது…", "படத்திலிருந்து படிக்கப்பட்ட தலைப்பு",
           "சரிபார்க்கப்படவில்லை: இது ஒரு செய்தியின் திரைப்பிடிப்பு; படக் கண்டறிவான் திரைப்பிடிப்புகளில் வேலை செய்யாது.",
           "திரைப்பிடிப்பில் உள்ள செய்தி: {t}."),
    "mr": ("फोटोतील मजकूर वाचला जात आहे…", "फोटोतून वाचलेली हेडलाइन",
           "तपासला नाही: हा बातमीचा स्क्रीनशॉट आहे, आणि फोटो डिटेक्टर स्क्रीनशॉटवर काम करत नाही.",
           "स्क्रीनशॉटमधील बातमी: {t}."),
}
for _lc, (_a, _b, _c, _d) in OCR.items():
    T[_lc].update(step_ocr=_a, ocr_used=_b, img_screenshot=_c, sum_shot=_d)


# images with written text (screenshots, news graphics, thumbnails)
TEXT_IMAGE = {
    "en": ("Text read from the image", "Not checked: the image contains written text (a screenshot or news graphic), and the photo detector does not work on such images.",
           "Result for the news written in the image: {t}.", "Hindi / Marathi"),
    "hi": ("तस्वीर में लिखा टेक्स्ट", "जाँच नहीं की गई: इस तस्वीर में लिखा हुआ टेक्स्ट है (स्क्रीनशॉट या न्यूज़ ग्राफ़िक), और फ़ोटो डिटेक्टर ऐसी तस्वीरों पर काम नहीं करता।",
           "तस्वीर में लिखी ख़बर का परिणाम: {t}।", "हिन्दी / मराठी"),
    "bn": ("ছবিতে লেখা টেক্সট", "পরীক্ষা করা হয়নি: ছবিতে লেখা রয়েছে (স্ক্রিনশট বা সংবাদ গ্রাফিক), আর ছবি ডিটেক্টর এমন ছবিতে কাজ করে না।",
           "ছবিতে লেখা খবরের ফলাফল: {t}।", "হিন্দি / মারাঠি"),
    "ta": ("படத்தில் எழுதப்பட்ட உரை", "சரிபார்க்கப்படவில்லை: இந்தப் படத்தில் எழுத்துகள் உள்ளன (திரைப்பிடிப்பு அல்லது செய்தி வரைகலை); படக் கண்டறிவான் இத்தகைய படங்களில் வேலை செய்யாது.",
           "படத்தில் எழுதப்பட்ட செய்தியின் முடிவு: {t}.", "இந்தி / மராத்தி"),
    "mr": ("चित्रात लिहिलेला मजकूर", "तपासला नाही: या चित्रात लिहिलेला मजकूर आहे (स्क्रीनशॉट किंवा बातमी ग्राफिक), आणि फोटो डिटेक्टर अशा चित्रांवर काम करत नाही.",
           "चित्रात लिहिलेल्या बातमीचा निकाल: {t}.", "हिंदी / मराठी"),
}
for _lc, (_a, _b, _c, _d) in TEXT_IMAGE.items():
    T[_lc].update(ocr_used=_a, img_screenshot=_b, sum_shot=_c)
    T[_lc]["lang_names"] = {**T[_lc]["lang_names"], "hi": _d}  # Devanagari text: Hindi and Marathi share the script


# compound claims: verified part by part
PARTS = {
    "en": ("PARTLY TRUE", "Some parts of the claim are true and some are false.", "The claim was checked in parts",
           "{a} of {n} parts are true ({p}% true)", "Checking part {i} of {n}…"),
    "hi": ("आंशिक रूप से सही", "दावे के कुछ हिस्से सही हैं और कुछ ग़लत।", "दावे को हिस्सों में जाँचा गया",
           "{n} में से {a} हिस्से सही ({p}% सही)", "{n} में से हिस्सा {i} जाँचा जा रहा है…"),
    "bn": ("আংশিক সত্য", "দাবির কিছু অংশ সত্য এবং কিছু অংশ মিথ্যা।", "দাবিটি অংশে অংশে যাচাই করা হয়েছে",
           "{n}টির মধ্যে {a}টি অংশ সত্য ({p}% সত্য)", "{n}টির মধ্যে {i} নম্বর অংশ যাচাই করা হচ্ছে…"),
    "ta": ("பகுதியளவு உண்மை", "கூற்றின் சில பகுதிகள் உண்மை, சில தவறு.", "கூற்று பகுதி பகுதியாகச் சரிபார்க்கப்பட்டது",
           "{n} பகுதிகளில் {a} உண்மை ({p}% உண்மை)", "{n} பகுதிகளில் {i}-வது பகுதி சரிபார்க்கப்படுகிறது…"),
    "mr": ("अंशतः खरे", "दाव्याचे काही भाग खरे आहेत आणि काही खोटे.", "दावा भागांमध्ये तपासला गेला",
           "{n} पैकी {a} भाग खरे ({p}% खरे)", "{n} पैकी भाग {i} तपासला जात आहे…"),
}
for _lc, (_a, _b, _c, _d, _e) in PARTS.items():
    T[_lc]["verdict"] = {**T[_lc]["verdict"], "Partly True": (_a, _b)}
    T[_lc].update(parts_title=_c, parts_score=_d, step_part=_e)


# a stored fact-check of the OPPOSITE claim was rated true -> the user's claim is false
FC_INV = {
    "en": "{src} fact-checked the opposite claim on {date} and rated it true. Your text says the opposite, so TruthLens marks it as false.",
    "hi": "{src} ने {date} को इसके उलटे दावे की जाँच की थी और उसे सही पाया। आपका टेक्स्ट उसका उलटा कहता है, इसलिए TruthLens इसे ग़लत मानता है।",
    "bn": "{src} {date} তারিখে এর বিপরীত দাবিটি যাচাই করে সেটিকে সত্য বলেছে। আপনার লেখা তার উল্টো কথা বলে, তাই TruthLens একে মিথ্যা ধরেছে।",
    "ta": "{src} {date} அன்று இதற்கு எதிரான கூற்றைச் சரிபார்த்து அதை உண்மை என மதிப்பிட்டது. உங்கள் உரை அதற்கு எதிராகச் சொல்வதால், TruthLens இதைத் தவறு எனக் குறிக்கிறது.",
    "mr": "{src} ने {date} रोजी याच्या उलट दाव्याची तपासणी केली आणि तो खरा ठरवला. तुमचा मजकूर त्याच्या उलट सांगतो, म्हणून TruthLens हा दावा खोटा मानते.",
}
for _lc, _s in FC_INV.items():
    T[_lc]["fc_inv"] = _s


def rating_category(r: str | None) -> str:
    r = (r or "").lower()
    if any(w in r for w in ("misleading", "partly", "half", "context", "mixture", "manipulated")):
        return "misleading" if "manipulated" not in r else "false"
    if any(w in r for w in ("false", "fake", "fabricated", "pants")):
        return "false"
    if "true" in r or "correct" in r:
        return "true"
    return "other"

# spouse claims ("X's wife is Y"): what the sources actually say
SPOUSE = {
    "en": {"spouse_yes": "The sources name {found} as the spouse, which matches the claim.",
           "spouse_no": "The sources name {found} as the spouse, not {claimed}.",
           "spouse_never": "The sources say these two never married."},
    "hi": {"spouse_yes": "स्रोतों में जीवनसाथी का नाम {found} बताया गया है, जो दावे से मेल खाता है।",
           "spouse_no": "स्रोतों में जीवनसाथी का नाम {found} बताया गया है, {claimed} नहीं।",
           "spouse_never": "स्रोतों के अनुसार इन दोनों की शादी कभी नहीं हुई।"},
    "bn": {"spouse_yes": "উৎসগুলিতে জীবনসঙ্গীর নাম {found} বলা হয়েছে, যা দাবির সঙ্গে মেলে।",
           "spouse_no": "উৎসগুলিতে জীবনসঙ্গীর নাম {found} বলা হয়েছে, {claimed} নয়।",
           "spouse_never": "উৎস অনুযায়ী এই দুজনের কখনও বিয়ে হয়নি।"},
    "ta": {"spouse_yes": "மூலங்கள் வாழ்க்கைத் துணையாக {found} என்று குறிப்பிடுகின்றன, இது கூற்றுடன் பொருந்துகிறது.",
           "spouse_no": "மூலங்கள் வாழ்க்கைத் துணையாக {found} என்று குறிப்பிடுகின்றன, {claimed} அல்ல.",
           "spouse_never": "மூலங்களின்படி இவர்கள் இருவரும் ஒருபோதும் திருமணம் செய்யவில்லை."},
    "mr": {"spouse_yes": "स्रोतांमध्ये जोडीदाराचे नाव {found} दिले आहे, जे दाव्याशी जुळते.",
           "spouse_no": "स्रोतांमध्ये जोडीदाराचे नाव {found} दिले आहे, {claimed} नाही.",
           "spouse_never": "स्रोतांनुसार या दोघांचे कधीही लग्न झाले नाही."},
}
for _lc, _d in SPOUSE.items():
    T[_lc].update(_d)
