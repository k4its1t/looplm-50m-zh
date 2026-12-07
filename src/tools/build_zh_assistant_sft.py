#!/usr/bin/env python3
import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import ahocorasick
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from benchmarks import CORE, json_rows, parquet_rows
from corpus import DATA, TOKENIZER_FILE, build_filter, digest, normalized, read_json, tokenize, write_json, write_tokens
from sft_data import ASSISTANT_SEPARATOR, FILE_NAMES, SFT_FORMAT, SFTBatches, read_sft_pack


SEED = 20261205
DISTILLED_PATH = HERE / 'sft-zh-assistant-distilled.jsonl'
OUTPUT_PACK = HERE / 'packed-SFT-zh-assistant'
SUPPLEMENT = HERE.parent / 'LoopLM-corpus-supplement'
ROUND3_DATA = HERE / 'round3-data'

# High-frequency Traditional-only characters (carefully verified not to be standard Simplified Chinese characters)
TRAD_ONLY_CHARS = set(
    '體國學發這為時會對說們業經書來點東車長開關見話語問頭過進還讓給應從後裡無現當種實機電産產動萬與於將義總結術計設號處務標準確據質調研製環節優化構建統籌專際網傳資區圖變廣歷聲畫觀選寫讀聽買賣錢價費銀廠館醫藥護衛養齡兒童婦親愛樂歡歲舊錄記認識證論談講評試題擇單雙組隊員領導幹輩師範圍繞線條層級聯結絡軟硬記憶體處理器服庫數據雲運算演深神經自然語言電腦科學工程安全資訊電子商務數位轉型'
    '麼麼嗎呢吧啊嗎個兩幾誰什麼哪裏邊際際況態勢變換錯誤難題解決方案設計實現過程細節重點關鍵基礎條件環境影響效果優勢缺點風險問題挑戰趨勢發展現狀未來規劃目標任務項目執行檢查測試驗證評估分析統計報告結果數據庫資料夾檔案瀏覽網頁網站連結鏈接伺服器客戶端使用者帳號密碼權限登錄註冊驗證碼通知訊息郵件附件下載上傳安裝設定配置啟動關閉運行狀態錯誤警告日誌紀錄備份還原恢復更新升級版本授權協議條款隱私政策聲明版權所有'
    '台灣臺灣香港澳門華語中文簡體繁體漢字詞彙語法語氣表達方式風格邏輯結構層次清晰流暢通順簡潔準確完整真實客觀具體生動豐富多樣靈活高效穩定可靠安全便利實用'
    '經濟政治文化社會歷史地理教育科技藝術體育娛樂旅遊美食健康醫療環保能源農業工業商業金融投資貿易市場價格產品服務品質客戶企業公司機構組織部門團隊員工管理制度政策法規條例標準規範監督檢查執法司法審判訴訟律師法院檢察院警察安全消防救援災害事故預警應急處置'
    '天氣氣候溫度濕度風力降雨降雪霧霾陽光空氣水質土壤森林草原海洋河流湖泊山脈地形資源生態保護污染治理節能減排低碳綠色可持續發展'
    '建築房屋裝修家具家電汽車交通鐵路高鐵地鐵飛機航班機場港口碼頭物流快遞運輸旅遊景點酒店民宿餐飲購物消費體驗評價推薦'
    '父母子女夫妻家庭朋友同事鄰居老師學生醫生護士病人客戶消費者市民群眾個人集體國家民族世界人類歷史傳統現代當代未來'
    '開闢創造發明創新突破領先優勢競爭力生產力效率效益貢獻價值意義作用影響程度範圍規模數量比例速度時間空間距離重量長度面積體積'
    '請謝謝對不起沒關係歡迎光臨再見祝好恭喜加油努力堅持奮鬥成功失敗勝利挫折困難問題解決辦法建議意見反饋討論交流合作共贏'
)
# Ensure no accidental Simplified Chinese characters exist in TRAD_ONLY_CHARS
# Keep only unambiguously Traditional-only codepoints:
_SIMPLIFIED_FALSE_POSITIVES = set(
    '后干发里台面制表准云才几只众个从体国学发这为时会说们业经书来点东车长开关见话语问头过进还让给应后无现当种实机电产动万与于将义总结术计设号处务标准确据质调研环优化构建统筹专际网传资区图变广历声画观选写读听买卖钱价费银厂馆医药护卫养龄儿童妇亲爱乐欢岁旧录记认识证论谈讲评试题择单双组队员领导辈师范围绕线条层级联结络软硬记忆处理服库据云算演深神经自然语言电脑科学工程安全资讯电子商务数位转型'
    '么吗呢吧啊两谁什么哪边际况态势变换错误难题解决方案设计实现过程细节重点关键基础条件环境影响效果优势缺点风险问题挑战趋势发展现状未来规划目标任务项目执行检查测试验证评估分析统计报告结果库资料夹档案浏览网页网站链接服务器客户端使用帐号密码权限登录注册验证码通知讯息邮件附件下载上传安装设定配置启动关闭运行状态错误警告日志纪录备份还原恢复更新升级版本授权协议条款隐私政策声明版权所有'
    '台湾香港澳门华语中文简体繁体汉字词汇语法语气表达方式风格逻辑结构层次清晰流畅通顺简洁准确完整真实客观具体生动丰富多样灵活高效稳定可靠安全便利实用'
    '经济政治文化社会历史地理教育科技艺术体育娱乐旅游美食健康医疗环保能源农业工业商业金融投资贸易市场价格产品服务品质客户企业公司机构组织部门团队员工管理制度政策法规条例标准规范监督检查执法司法审判诉讼律师法院检察院警察安全消防救援灾害事故预警应急处置'
    '天气气候温度湿度风力降雨降雪雾霾阳光空气水质土壤森林草原海洋河流湖泊山脉地形资源生态保护污染治理节能减排低碳绿色可持续发展'
    '建筑房屋装修家具家电汽车交通铁路高铁地铁飞机航班机场港口码头物流快递运输旅游景点酒店民宿餐饮购物消费体验评价推荐'
    '父母子女夫妻家庭朋友同事邻居老师学生医生护士病人客户消费者市民群众个人集体国家民族世界人类历史传统现代当代未来'
    '开辟创造发明创新突破领先优势竞争力生产力效率效益贡献价值意义作用影响程度范围规模数量比例速度时间空间距离重量长度面积体积'
    '请谢谢对不起没关系欢迎光临再见祝好恭喜加油努力坚持奋斗成功失败胜利挫折困难问题解决办法建议意见反馈讨论交流合作共赢'
    '非和成子小大中人日天月年水火木金土上下左右前后高低大小多少长短好坏美丑新旧真假对错是非有无能会可要就都在了的着过吗呢吧啊'
)
TRAD_ONLY_CHARS -= _SIMPLIFIED_FALSE_POSITIVES

HAN_RE = re.compile(r'[\u4e00-\u9fff]')
SENTENCE_RE = re.compile(r'[^。！？\n]+[。！？]+[”’」』）]?')
URL_EMAIL_CONTACT_RE = re.compile(
    r'(?:https?://|www\.|[\w.+-]+@[\w-]+\.[\w.-]+|(?:QQ|微信|VX|vx|WeChat|电话|手机|热线)\s*[:：]?\s*[A-Za-z0-9_-]{5,}|1[3-9]\d{9})',
    re.I,
)
MD_TABLE_OR_CODE_RE = re.compile(r'(?:\|[^|\n]+\||```|</?[a-z]+>|<\|(?:user|assistant)\|>)', re.I)
SPAM_PROMO_RE = re.compile(
    r'点击下载|免费下载|限时优惠|在线咨询|微信联系|联系客服|立即报名|立即购买|马上加盟|加盟费|最新报价|本站提供|欢迎收藏|分享到朋友圈|本文小编|文章由.{0,12}整理发布|免费在线阅读|全文免费阅读|小说最新章节|百度网盘下载|备用网址|博彩|时时彩|北京赛车|百家乐|棋牌|刷单|破解版|下一篇|上一篇|返回首页|联系我们|版权声明|澳洲幸运\d*|幸运飞艇|六合彩|加拿大28|极速赛车|分分彩|威尼斯人|新葡京|太阳城|娱乐城|开奖直播'
)
REFUSAL_META_RE = re.compile(r'作为(?:一名|一个)?\s*(?:AI|人工智能|语言模型)|很抱歉|我无法|不能回答|无法提供|以下(?:是|为)|概括如下|总结如下|改写如下')
PREAMBLE_RE = re.compile(r'^(?:好的[，,。：:\s]*|以下(?:是|为您)(?:概括|总结|改写|整理)(?:的内容|如下)?[：:\s]*|(?:概括|总结|摘要|改写)(?:如下|结果)?[：:\s]*)')

SUMMARY_TEMPLATES = [
    '用一到两句中文概括这段材料的主要信息。\n\n{passage}',
    '请简要总结下面这段话的核心内容。\n\n{passage}',
    '请用简短的中文概括以下段落的要点：\n{passage}',
    '总结这段文字的主要意思：\n{passage}',
]

REWRITE_TEMPLATES = [
    '把下面一段话改写成更清楚、自然的中文，保留其中的主要事实和关系。\n\n{passage}',
    '请将下面这段话改写得更通顺简洁，不要遗漏关键信息：\n{passage}',
    '请用更清晰流畅的中文重新表述这段内容：\n{passage}',
    '润色并改写下面这段文字，保持原意不变：\n{passage}',
]


def has_trad_only(text):
    return any(ch in TRAD_ONLY_CHARS for ch in text)


def has_repeat_loop(text, ngram_len=6, max_count=3):
    compact = re.sub(r'\s+', '', text)
    if len(compact) < ngram_len * max_count:
        return False
    counts = Counter(compact[i:i + ngram_len] for i in range(len(compact) - ngram_len + 1))
    return any(c >= max_count for c in counts.values())


def clean_text_basic(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\u200b', '').replace('\ufeff', '')
    return re.sub(r'[\x00-\x08\x0b-\x1f\x7f]', '', text).strip()


def extract_clean_passage(text):
    text = clean_text_basic(text)
    if not text or has_trad_only(text):
        return None
    if URL_EMAIL_CONTACT_RE.search(text) or MD_TABLE_OR_CODE_RE.search(text) or SPAM_PROMO_RE.search(text):
        return None
    sentences = [m.group(0).strip() for m in SENTENCE_RE.finditer(text)]
    if len(sentences) < 2:
        return None
    # Build a 2-to-4 sentence clean chunk of 100..190 chars so prompt+answer fits <= 440 tokens cleanly
    best = None
    for start in range(min(3, len(sentences))):
        buf = ''
        for sent in sentences[start:]:
            if len(sent) < 12 or len(sent) > 130:
                break
            cand = f'{buf}{sent}' if not buf else f'{buf}{sent}'
            if len(cand) > 190:
                break
            buf = cand
            if 100 <= len(buf) <= 190:
                best = buf
        if best is not None:
            break
    if best is None:
        return None
    han_cnt = len(HAN_RE.findall(best))
    if han_cnt / len(best) < 0.72:
        return None
    ascii_alnum = sum(1 for ch in best if ch.isascii() and ch.isalnum())
    if ascii_alnum / len(best) > 0.20:
        return None
    if has_repeat_loop(best):
        return None
    return best


def build_round3_dev_filter():
    automaton = ahocorasick.Automaton(ahocorasick.STORE_INTS)
    for item in json_rows(ROUND3_DATA / 'zh_tasks_dev.jsonl'):
        body = normalized(item.get('prompt', ''))
        if len(body) >= 40:
            last = len(body) - 40
            for offset in (0, last // 2, last):
                automaton.add_word(body[offset:offset + 40], 1)
    for row in parquet_rows(ROUND3_DATA / 'zh_web_dev.parquet', ['text']):
        body = normalized(row['text'])
        if len(body) >= 40:
            last = len(body) - 40
            for offset in (0, last // 2, last):
                automaton.add_word(body[offset:offset + 40], 1)
    automaton.make_automaton()
    return automaton


def matches_any_filter(text, data_filter, r3_filter):
    body = normalized(text)
    if not body:
        return True
    for _ in data_filter.iter(body):
        return True
    for _ in r3_filter.iter(body):
        return True
    return False


def ask_gemma(endpoint, prompt, seed):
    payload = {
        'model': 'looplm-gemma-teacher',
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.2,
        'max_tokens': 210,
        'seed': seed,
        'chat_template_kwargs': {'enable_thinking': False},
        'cache_prompt': False,
        'stream': False,
    }
    opener = build_opener(ProxyHandler({}))
    req = Request(
        f'{endpoint}/v1/chat/completions',
        data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    for attempt in range(3):
        try:
            with opener.open(req, timeout=120) as resp:
                result = json.load(resp)
            break
        except HTTPError as err:
            if err.code < 500 or attempt == 2:
                raise RuntimeError(f'Gemma HTTP {err.code}: {err.read(300)}') from err
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(1 + attempt)
    return (result['choices'][0]['message'].get('content') or '').strip()


def clean_gemma_answer(raw):
    ans = clean_text_basic(raw)
    ans = PREAMBLE_RE.sub('', ans).strip()
    if ans.startswith(('"', '“', "'")) and ans.endswith(('"', '”', "'")) and len(ans) >= 2:
        ans = ans[1:-1].strip()
    ans = re.sub(r'^\s*(?:[-*•]|\d+[.、])\s*', '', ans).strip()
    ans = re.sub(r'\s+', ' ', ans).strip()
    return ans


def validate_gemma_answer(kind, passage, raw_ans, user_prompt, sp):
    ans = clean_gemma_answer(raw_ans)
    if not ans:
        return None, 'empty'
    if has_trad_only(ans):
        return None, 'traditional'
    if REFUSAL_META_RE.search(ans):
        return None, 'refusal_or_meta'
    if URL_EMAIL_CONTACT_RE.search(ans) or MD_TABLE_OR_CODE_RE.search(ans):
        return None, 'markup_or_contact'
    if ans[-1] not in '。！？':
        return None, 'no_end_punct'
    if has_repeat_loop(ans):
        return None, 'repeat_loop'
    if kind == 'summary':
        if not (18 <= len(ans) <= 110 and len(ans) <= 0.78 * len(passage)):
            return None, 'summary_length'
    else:
        if not (0.45 * len(passage) <= len(ans) <= 1.20 * len(passage)):
            return None, 'rewrite_length'
        p_norm = re.sub(r'\W+', '', passage)
        a_norm = re.sub(r'\W+', '', ans)
        if not p_norm or a_norm == p_norm:
            return None, 'rewrite_identical'
        p_chars = set(HAN_RE.findall(passage))
        a_chars = set(HAN_RE.findall(ans))
        overlap = len(p_chars & a_chars) / max(1, len(p_chars))
        if overlap < 0.35:
            return None, 'rewrite_low_overlap'
    full_text = f'<|user|>\n{user_prompt}\n<|assistant|>\n{ans}'
    if len(sp.encode(full_text)) > 480:
        return None, 'token_limit'
    return ans, 'ok'


def cmd_distill(args):
    sp = tokenize(DATA / TOKENIZER_FILE)
    data_filter = build_filter(DATA)
    r3_filter = build_round3_dev_filter()
    r3_manifest = read_json(ROUND3_DATA / 'manifest.json')
    heldout_sites = set(r3_manifest['split']['heldout_site_names'])

    existing = {}
    if args.output.exists():
        for line in args.output.read_text(encoding='utf-8').splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec['source_id']] = rec
    counts = Counter(r['task'] for r in existing.values())
    print(f'Loaded {len(existing)} existing distilled items: {dict(counts)}', flush=True)
    if counts['summary'] >= args.per_task and counts['rewrite'] >= args.per_task:
        print('Target already reached.', flush=True)
        return

    # Collect high-quality Simplified Chinese candidates sorted by quality_score desc
    candidates = []
    pf = pq.ParquetFile(ROUND3_DATA / 'zh_web_train.parquet')
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=['id', 'site', 'text', 'quality_score'])
        for sid, site, text, qscore in zip(
            tbl['id'].to_pylist(), tbl['site'].to_pylist(), tbl['text'].to_pylist(), tbl['quality_score'].to_pylist()
        ):
            if sid in existing or site in heldout_sites or qscore < 4.2:
                continue
            passage = extract_clean_passage(text)
            if passage is None:
                continue
            if matches_any_filter(passage, data_filter, r3_filter):
                continue
            candidates.append((float(qscore), sid, site, passage))

    rng = random.Random(SEED)
    candidates.sort(key=lambda x: (-x[0], x[1]))
    # Keep top ~8000 highest quality and shuffle slightly within top pool for topic diversity
    pool = candidates[:8000]
    rng.shuffle(pool)
    print(f'Found {len(candidates)} clean candidate passages; working pool={len(pool)}', flush=True)

    need_summary = max(0, args.per_task - counts['summary'])
    need_rewrite = max(0, args.per_task - counts['rewrite'])
    jobs = []
    idx = 0
    for kind, need in (('summary', need_summary), ('rewrite', need_rewrite)):
        # Over-provision 1.5x jobs in queue so rejections still finish
        cap = int(need * 1.6) + 20
        added = 0
        while added < cap and idx < len(pool):
            qscore, sid, site, passage = pool[idx]
            idx += 1
            jobs.append((kind, added, qscore, sid, site, passage))
            added += 1

    def run_one(job):
        kind, t_idx, qscore, sid, site, passage = job
        if kind == 'summary':
            teacher_prompt = (
                '请用一到两句简洁流畅的简体中文概括下面这段文字的核心信息，直接输出概括结果，'
                '不要加“好的”“总结如下”等任何前缀，也不要编造原文没有的事实。\n\n' + passage
            )
            user_prompt = SUMMARY_TEMPLATES[t_idx % len(SUMMARY_TEMPLATES)].format(passage=passage)
        else:
            teacher_prompt = (
                '请将下面这段文字改写成更通顺、自然、清楚的简体中文，保留主要事实和逻辑关系，'
                '直接输出改写后的正文，不要加任何前缀或解释。\n\n' + passage
            )
            user_prompt = REWRITE_TEMPLATES[t_idx % len(REWRITE_TEMPLATES)].format(passage=passage)
        raw = ask_gemma(args.endpoint, teacher_prompt, SEED + hash(sid) % 100000)
        ans, reason = validate_gemma_answer(kind, passage, raw, user_prompt, sp)
        return kind, sid, site, qscore, user_prompt, ans, reason

    reject_reasons = Counter()
    start_t = time.monotonic()
    with args.output.open('a', encoding='utf-8') as out_f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        pending = {}
        job_iter = iter(jobs)
        for _ in range(min(args.workers * 2, len(jobs))):
            try:
                j = next(job_iter)
                pending[ex.submit(run_one, j)] = j
            except StopIteration:
                break
        while pending:
            done_fut = next(as_completed(pending))
            pending.pop(done_fut)
            kind, sid, site, qscore, user_prompt, ans, reason = done_fut.result()
            if ans is not None and counts[kind] < args.per_task:
                rec = {
                    'id': f'distill-{kind}-{sid}',
                    'source_id': sid,
                    'site': site,
                    'task': kind,
                    'quality_score': round(qscore, 4),
                    'prompt': user_prompt,
                    'answer': ans,
                    'text': f'<|user|>\n{user_prompt}\n<|assistant|>\n{ans}',
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                out_f.flush()
                counts[kind] += 1
                total_done = counts['summary'] + counts['rewrite']
                if total_done % 50 == 0 or (counts['summary'] >= args.per_task and counts['rewrite'] >= args.per_task):
                    elapsed = time.monotonic() - start_t
                    print(
                        f'Distilled summary={counts["summary"]}/{args.per_task} '
                        f'rewrite={counts["rewrite"]}/{args.per_task} '
                        f'elapsed={elapsed:.1f}s rejects={dict(reject_reasons)}',
                        flush=True,
                    )
            else:
                if ans is None:
                    reject_reasons[reason] += 1
            if counts['summary'] >= args.per_task and counts['rewrite'] >= args.per_task:
                for f in list(pending):
                    f.cancel()
                break
            # Refill next needed job
            while True:
                try:
                    j = next(job_iter)
                except StopIteration:
                    break
                if counts[j[0]] < args.per_task:
                    pending[ex.submit(run_one, j)] = j
                    break

    print(f'Finished distillation: {dict(counts)}, rejects={dict(reject_reasons)}', flush=True)


def encode_sft_record(identifier, task, text, sp, max_tokens=384):
    prompt, sep, ans = text.partition(ASSISTANT_SEPARATOR)
    if not sep or not ans.strip() or not prompt.startswith('<|user|>\n'):
        return None
    prefix = sp.encode(prompt + sep)
    full = sp.encode(text)
    if not (0 < len(prefix) < len(full) <= max_tokens - 1) or full[:len(prefix)] != prefix:
        return None
    ids = [sp.bos_id(), *full, sp.eos_id()]
    first_answer = len(prefix) + 1
    return (identifier, task, ids, first_answer)


def cmd_pack(args):
    data_manifest = read_json(DATA / 'manifest.json')
    tok_path = DATA / TOKENIZER_FILE
    sp = tokenize(tok_path)
    tok_sha = digest(tok_path)
    data_manifest_sha = digest(DATA / 'manifest.json')

    data_filter = build_filter(DATA)
    r3_filter = build_round3_dev_filter()
    rng = random.Random(SEED)

    # 1. General Chinese QA (OL-CC, target 4,800)
    olcc_candidates = []
    pf = pq.ParquetFile(DATA / 'training/pretrain/instruction_qa.parquet')
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=['id', 'source', 'text'])
        for sid, src, raw_txt in zip(tbl['id'].to_pylist(), tbl['source'].to_pylist(), tbl['text'].to_pylist()):
            if 'OL-CC' not in src:
                continue
            txt = clean_text_basic(raw_txt)
            if txt.count('<|user|>\n') != 1 or txt.count(ASSISTANT_SEPARATOR) != 1 or not txt.startswith('<|user|>\n'):
                continue
            prompt, _, ans = txt.partition(ASSISTANT_SEPARATOR)
            ans_s = ans.strip()
            if not ans_s or has_trad_only(txt) or has_repeat_loop(ans_s):
                continue
            if REFUSAL_META_RE.search(ans_s) or MD_TABLE_OR_CODE_RE.search(ans_s):
                continue
            if matches_any_filter(txt, data_filter, r3_filter):
                continue
            ans_toks = len(sp.encode(ans_s))
            if not (8 <= ans_toks <= 180):
                continue
            rec = encode_sft_record(f'olcc-{sid}', 'general_qa', f'{prompt}{ASSISTANT_SEPARATOR}{ans_s}', sp, max_tokens=384)
            if rec is not None:
                olcc_candidates.append(rec)

    rng.shuffle(olcc_candidates)
    olcc_selected = olcc_candidates[:args.olcc_target]
    print(f'OL-CC clean candidates={len(olcc_candidates)}, selected={len(olcc_selected)}', flush=True)
    if len(olcc_selected) < 3500:
        raise RuntimeError(f'Too few clean OL-CC examples: {len(olcc_selected)}')

    # 2. Distilled summary & rewrite (1,200)
    distilled_selected = []
    for line in args.distilled.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rec = encode_sft_record(row['id'], f'zh_{row["task"]}', row['text'], sp, max_tokens=480)
        if rec is not None:
            distilled_selected.append(rec)
    print(f'Distilled selected={len(distilled_selected)}', flush=True)

    # 3. Math & Reasoning Anchor (up to 1,000: 147 gsm8k_zh + 453 calc_ape210k + 400 verified_reasoning)
    math_selected = []
    gsm_rows = list(parquet_rows(SUPPLEMENT / 'gsm8k_zh_train.parquet', ['id', 'text']))
    rng.shuffle(gsm_rows)
    for row in gsm_rows:
        txt = clean_text_basic(row['text'])
        if has_trad_only(txt) or matches_any_filter(txt, data_filter, r3_filter):
            continue
        _, _, ans = txt.partition(ASSISTANT_SEPARATOR)
        if len(sp.encode(ans)) > 160:
            continue
        rec = encode_sft_record(f'gsm8k-{row["id"]}', 'math_zh', txt, sp, max_tokens=384)
        if rec is not None:
            math_selected.append(rec)

    need_ape = max(0, 600 - len(math_selected))
    ape_pf = pq.ParquetFile(SUPPLEMENT / 'calc_ape210k_train.parquet')
    ape_pool = []
    for rg in range(ape_pf.num_row_groups):
        tbl = ape_pf.read_row_group(rg, columns=['id', 'text'])
        for sid, raw_txt in zip(tbl['id'].to_pylist(), tbl['text'].to_pylist()):
            ape_pool.append((sid, raw_txt))
        if len(ape_pool) >= 20000:
            break
    rng.shuffle(ape_pool)
    for sid, raw_txt in ape_pool:
        if len(math_selected) >= 600:
            break
        txt = clean_text_basic(raw_txt)
        if has_trad_only(txt) or matches_any_filter(txt, data_filter, r3_filter):
            continue
        _, _, ans = txt.partition(ASSISTANT_SEPARATOR)
        if len(sp.encode(ans)) > 160:
            continue
        rec = encode_sft_record(f'ape-{sid}', 'math_zh', txt, sp, max_tokens=384)
        if rec is not None:
            math_selected.append(rec)

    reasoning_by_task = defaultdict(list)
    for row in parquet_rows(SUPPLEMENT / 'verified_reasoning_train.parquet', ['id', 'task', 'text']):
        reasoning_by_task[row['task']].append((row['id'], row['text']))
    reasoning_selected = []
    for task in CORE:
        pool = reasoning_by_task[task]
        rng.shuffle(pool)
        cnt = 0
        for sid, raw_txt in pool:
            if cnt >= 100:
                break
            txt = clean_text_basic(raw_txt)
            if matches_any_filter(txt, data_filter, r3_filter):
                continue
            rec = encode_sft_record(f'reason-{task}-{sid}', f'reasoning_{task}', txt, sp, max_tokens=384)
            if rec is not None:
                reasoning_selected.append(rec)
                cnt += 1

    print(f'Math anchor={len(math_selected)}, Reasoning anchor={len(reasoning_selected)}', flush=True)

    examples = olcc_selected + distilled_selected + math_selected + reasoning_selected
    seen_ids = set()
    deduped = []
    for ex in examples:
        if ex[0] not in seen_ids:
            seen_ids.add(ex[0])
            deduped.append(ex)
    examples = deduped
    rng.shuffle(examples)

    output = args.output.resolve()
    if output.exists():
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sft-zh-', dir=output.parent) as tmp_dir:
        folder = Path(tmp_dir)
        offset = answer_targets = 0
        tasks = Counter()
        index = []
        with (folder / 'tokens.u16').open('wb') as data_f, (folder / 'selection.jsonl').open('w', encoding='utf-8') as log_f:
            for identifier, task, ids, first_answer in examples:
                length = len(ids)
                target_count = length - first_answer
                write_tokens(data_f, ids)
                index.append((offset, length, first_answer))
                log_f.write(json.dumps({
                    'id': identifier,
                    'task': task,
                    'prompt_tokens': first_answer - 1,
                    'answer_targets_including_eos': target_count,
                }, ensure_ascii=False) + '\n')
                offset += length
                answer_targets += target_count
                tasks[task] += 1
        np.asarray(index, dtype='<u4').tofile(folder / 'index.u32')
        shutil.copyfile(tok_path, folder / 'tokenizer.model')
        info = {
            'schema': 1,
            'format': SFT_FORMAT,
            'selection': {
                'seed': SEED,
                'olcc_examples': len(olcc_selected),
                'distilled_examples': len(distilled_selected),
                'math_examples': len(math_selected),
                'reasoning_examples': len(reasoning_selected),
            },
            'tokenizer_sha256': tok_sha,
            'data_manifest_sha256': data_manifest_sha,
            'examples': len(examples),
            'examples_by_task': dict(tasks),
            'encoded_tokens_including_bos': offset,
            'max_input_tokens': max(len(ids) - 1 for _, _, ids, _ in examples),
            'supervised_targets': answer_targets,
            'files': {file: digest(folder / file) for file in FILE_NAMES},
        }
        write_json(folder / 'manifest.json', info)
        SFTBatches(folder, read_sft_pack(folder), context=512)
        folder.rename(output)
    print(f'Packed {len(examples):,} examples ({answer_targets:,} answer targets) into {output}', flush=True)
    print('Task breakdown:', dict(tasks), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('distill')
    d.add_argument('--endpoint', default='http://127.0.0.1:18238')
    d.add_argument('--per-task', type=int, default=600)
    d.add_argument('--workers', type=int, default=2)
    d.add_argument('--output', type=Path, default=DISTILLED_PATH)

    p = sub.add_parser('pack')
    p.add_argument('--distilled', type=Path, default=DISTILLED_PATH)
    p.add_argument('--olcc-target', type=int, default=4800)
    p.add_argument('--output', type=Path, default=OUTPUT_PACK)
    args = parser.parse_args()
    if args.cmd == 'distill':
        cmd_distill(args)
    else:
        cmd_pack(args)


if __name__ == '__main__':
    main()
