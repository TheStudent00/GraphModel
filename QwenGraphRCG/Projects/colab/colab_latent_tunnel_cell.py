#@title 5. Multi-Model Hot-Swappable Latent + OpenAI Tunnel for `@host-vc` (Supports Remote `/v1/admin/switch_model`!)
# Paste & run this ONCE — `@host-vc` can then remotely swap between DeepSeek-Coder-V2-Lite, Qwen-14B/32B, and DeepSeek-R1-Distill without touching Colab!
START_OPENAI_TUNNEL = True  #@param {type:"boolean"}
INITIAL_MODEL_ID = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"  #@param {type:"string"}

if START_OPENAI_TUNNEL:
    import datetime, gc, json, math, re, secrets, shutil, subprocess, threading, time, torch
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not shutil.which('cloudflared'):
        subprocess.run(
            ['wget', '-q', 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', '-O', '/usr/local/bin/cloudflared'],
            check=True,
        )
        subprocess.run(['chmod', '+x', '/usr/local/bin/cloudflared'], check=True)

    TUNNEL_BRIDGE_AUTH = secrets.token_urlsafe(24)
    GPU_LOCK = threading.Lock()
    STATE = {'model': None, 'tokenizer': None, 'model_id': None, 'quant': None, 'srv_backend': None, 'latent_engine': None}

    def _l2_normalize_vec(vec):
        norm_sq = sum(float(v) * float(v) for v in vec)
        if norm_sq <= 1e-12:
            return [0.0 for _ in vec]
        inv = 1.0 / math.sqrt(norm_sq)
        return [round(float(v) * inv, 6) for v in vec]

    class ColabLatentServerEngine:
        """GPU PyTorch latent engine keeping internal Pyramid & RCG steps in embedding space (zero `.generate()`)."""

        def __init__(self, mdl, tok, tau=0.7, max_input_tokens=512, soft_encode_tokens=8):
            self.model = mdl
            self.tokenizer = tok
            self.tau = float(tau)
            self.max_input_tokens = int(max_input_tokens)
            self.soft_encode_tokens = int(soft_encode_tokens)
            self.latent_store = {}
            self._lock = threading.Lock()
            self._seq = 0
            self.counts = {'encode_batches': 0, 'mix_batches': 0, 'generates': 0, 'inspects': 0}

        def _alloc_id(self):
            with self._lock:
                self._seq += 1
                return f'latent://L_{self._seq:05d}'

        def _embedding_weight(self):
            return self.model.get_input_embeddings().weight

        def _model_device(self):
            dev = getattr(self.model, 'device', None)
            if dev is not None:
                return dev
            return self._embedding_weight().device

        def _pool_sig64(self, tensor):
            mean_vec = tensor.float().mean(dim=0)
            d = int(mean_vec.shape[0])
            if d >= 64:
                stride = max(1, d // 64)
                folded = [float(mean_vec[i * stride : min(d, (i + 1) * stride)].mean().item()) for i in range(64)]
            else:
                raw = [float(x) for x in mean_vec.tolist()]
                folded = [raw[i % d] for i in range(64)]
            return _l2_normalize_vec(folded)

        def _decode_top_tokens(self, soft_probs, limit=6):
            top_ids = soft_probs.argmax(dim=-1).tolist()
            out = []
            for tid in top_ids:
                tok = str(self.tokenizer.decode([int(tid)], skip_special_tokens=True)).strip()
                if tok and tok not in out:
                    out.append(tok)
                if len(out) >= limit:
                    break
            return out or ['latent']

        def _encode_tokens_to_embeds(self, text):
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                ids = [int(getattr(self.tokenizer, 'eos_token_id', 0) or 0)]
            t_ids = torch.tensor([ids], dtype=torch.long, device=self._model_device())
            return self._embedding_weight()[t_ids].squeeze(0)

        def encode_batch(self, items, max_vecs=128):
            if not items:
                return []
            t0 = time.perf_counter()
            self.counts['encode_batches'] += 1
            max_vecs = max(16, int(max_vecs))
            m_soft = min(self.soft_encode_tokens, max(4, max_vecs // 4))
            keep_cap = max(4, max_vecs - m_soft)
            pad_id = getattr(self.tokenizer, 'pad_token_id', None)
            if pad_id is None:
                pad_id = getattr(self.tokenizer, 'eos_token_id', 0) or 0

            tokenized = []
            for it in items:
                ids = list(self.tokenizer.encode(str(it.get('text', '')), add_special_tokens=True))[: self.max_input_tokens]
                tokenized.append(ids or [int(pad_id)])
            max_len = max(len(ids) for ids in tokenized)
            dev = self._model_device()
            batch_ids = torch.full((len(tokenized), max_len), int(pad_id), dtype=torch.long, device=dev)
            batch_mask = torch.zeros((len(tokenized), max_len), dtype=torch.long, device=dev)
            for row_i, ids in enumerate(tokenized):
                batch_ids[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
                batch_mask[row_i, : len(ids)] = 1

            E = self._embedding_weight()
            with torch.no_grad():
                out = self.model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False)
                probs_all = torch.softmax(out.logits.float() / self.tau, dim=-1)

            per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(items))
            results = []
            for row_i, it in enumerate(items):
                seq_len = len(tokenized[row_i])
                seq_embeds = E[batch_ids[row_i, :seq_len]]
                row_probs = probs_all[row_i, :seq_len, :]
                entropy = -(row_probs * torch.log(torch.clamp(row_probs, min=1e-9))).sum(dim=-1)
                if seq_len <= keep_cap:
                    e_sal = seq_embeds
                else:
                    _, top_idx = torch.topk(-entropy, k=keep_cap)
                    s_idx, _ = torch.sort(top_idx)
                    e_sal = seq_embeds[s_idx]
                tail_probs = row_probs[max(0, seq_len - m_soft) : seq_len, :]
                if tail_probs.shape[0] < m_soft:
                    rep = (m_soft + tail_probs.shape[0] - 1) // max(1, tail_probs.shape[0])
                    tail_probs = tail_probs.repeat((rep, 1))[:m_soft]
                e_soft = torch.matmul(tail_probs.to(dtype=E.dtype), E)
                tensor = torch.cat([e_sal, e_soft], dim=0).detach()
                lid = self._alloc_id()
                sig64 = self._pool_sig64(tensor)
                top_tokens = self._decode_top_tokens(tail_probs)
                shape = [int(tensor.shape[0]), int(tensor.shape[1])]
                self.latent_store[lid] = {'tensor': tensor, 'shape': shape, 'sig64': sig64, 'top_tokens': top_tokens}
                results.append({'latent_id': lid, 'shape': shape, 'sig64': sig64, 'top_tokens': top_tokens, 'elapsed_ms': round(per_item_ms, 2)})
            return results

        def mix_batch(self, ops):
            if not ops:
                return []
            t0 = time.perf_counter()
            self.counts['mix_batches'] += 1
            E = self._embedding_weight()
            d_model = int(E.shape[1])
            dev = self._model_device()
            sep_embed = self._encode_tokens_to_embeds('\n---\n')

            seqs, p_slices, in_lists, anchors, max_vecs_l = [], [], [], [], []
            for op in ops:
                role = str(op.get('role', 'mix'))
                instr = str(op.get('instruction', role))
                in_ids = [str(x) for x in op.get('inputs', []) if x]
                anchor_id = op.get('anchor_id')
                max_vecs = max(16, int(op.get('max_vecs', 128)))
                soft_tokens = max(4, min(int(op.get('soft_tokens', 16)), max_vecs // 2))
                prefix = self._encode_tokens_to_embeds(f'[LATENT_OP:{role}] {instr}\n')
                p_base = self._encode_tokens_to_embeds('[COMPRESS_SUMMARY_TOKENS]:' + (' .' * max(1, soft_tokens)))
                probe = p_base[-soft_tokens:] if p_base.shape[0] >= soft_tokens else p_base
                parts, in_tens = [prefix], []
                for idx, lid in enumerate(in_ids):
                    rec = self.latent_store.get(lid)
                    if rec is None:
                        raise KeyError(f'Unknown latent_id: {lid}')
                    if idx > 0:
                        parts.append(sep_embed)
                    parts.append(rec['tensor'])
                    in_tens.append(rec['tensor'])
                body = torch.cat(parts, dim=0)
                p_start = int(body.shape[0])
                full = torch.cat([body, probe], dim=0)
                seqs.append(full)
                p_slices.append((p_start, int(full.shape[0])))
                in_lists.append(in_tens)
                anchors.append(self.latent_store[str(anchor_id)]['tensor'] if anchor_id and str(anchor_id) in self.latent_store else None)
                max_vecs_l.append(max_vecs)

            max_seq = max(int(s.shape[0]) for s in seqs)
            batch_embeds = torch.zeros((len(seqs), max_seq, d_model), dtype=E.dtype, device=dev)
            batch_mask = torch.zeros((len(seqs), max_seq), dtype=torch.long, device=dev)
            for row_i, seq in enumerate(seqs):
                L = int(seq.shape[0])
                batch_embeds[row_i, :L, :] = seq
                batch_mask[row_i, :L] = 1

            with torch.no_grad():
                out = self.model(inputs_embeds=batch_embeds, attention_mask=batch_mask, use_cache=False)
                logits = out.logits

            per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(ops))
            results = []
            for row_i, op in enumerate(ops):
                p0, p1 = p_slices[row_i]
                probe_probs = torch.softmax(logits[row_i, p0:p1, :].float() / self.tau, dim=-1)
                e_soft = torch.matmul(probe_probs.to(dtype=E.dtype), E)
                keep_budget = max(4, max_vecs_l[row_i] - int(e_soft.shape[0]))
                kept = []
                anc = anchors[row_i]
                if anc is not None and int(anc.shape[0]) > 0:
                    a_take = min(int(anc.shape[0]), max(4, keep_budget // 2))
                    kept.append(anc[:a_take])
                    rem = max(0, keep_budget - a_take)
                else:
                    rem = keep_budget
                if rem > 0 and in_lists[row_i]:
                    per_in = max(2, rem // len(in_lists[row_i]))
                    for ten in in_lists[row_i]:
                        nr = int(ten.shape[0])
                        kept.append(ten if nr <= per_in else ten[:: max(1, nr // per_in)][:per_in])
                mixed = torch.cat([torch.cat(kept, dim=0)[:keep_budget], e_soft], dim=0).detach() if kept else e_soft.detach()
                lid = self._alloc_id()
                sig64 = self._pool_sig64(mixed)
                top_tokens = self._decode_top_tokens(probe_probs)
                shape = [int(mixed.shape[0]), int(mixed.shape[1])]
                self.latent_store[lid] = {'tensor': mixed, 'shape': shape, 'sig64': sig64, 'top_tokens': top_tokens}
                results.append({'latent_id': lid, 'shape': shape, 'sig64': sig64, 'top_tokens': top_tokens, 'elapsed_ms': round(per_item_ms, 2)})
            return results

        def generate(self, system, latent_ids, prompt, max_tokens=1400):
            t0 = time.perf_counter()
            self.counts['generates'] += 1
            is_r1 = 'r1-distill' in str(STATE.get('model_id') or '').lower()
            sys_str = f'{system}\n' if '<|im_start|>' in system else f'<|system|>\n{system}\n<|context_latents|>\n'
            asst_tail = '\n<|assistant|>\n<think>\n</think>\n' if is_r1 else '\n<|assistant|>\n'
            usr_str = f'\n{prompt}\n' if '<|im_start|>assistant' in prompt else f'\n<|task|>\n{prompt}{asst_tail}'
            sys_e = self._encode_tokens_to_embeds(sys_str)
            sep_e = self._encode_tokens_to_embeds('\n---\n')
            usr_e = self._encode_tokens_to_embeds(usr_str)
            parts = [sys_e]
            for idx, lid in enumerate(latent_ids):
                rec = self.latent_store.get(lid)
                if rec is None:
                    continue
                if idx > 0:
                    parts.append(sep_e)
                parts.append(rec['tensor'])
            parts.append(usr_e)
            inputs_embeds = torch.cat(parts, dim=0).unsqueeze(0)
            attn = torch.ones((1, int(inputs_embeds.shape[1])), dtype=torch.long, device=self._model_device())
            pad_id = getattr(self.tokenizer, 'pad_token_id', None)
            if pad_id is None:
                pad_id = getattr(self.tokenizer, 'eos_token_id', 0) or 0
            gen_kwargs = dict(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=int(max_tokens),
                do_sample=False,
                pad_token_id=int(pad_id),
            )
            # DeepSeek-V2 DynamicCache compatibility on older/newer transformers: fallback to use_cache=False if cache API mismatches
            with torch.no_grad():
                try:
                    gen_ids = self.model.generate(**gen_kwargs)
                except AttributeError:
                    gen_kwargs['use_cache'] = False
                    gen_ids = self.model.generate(**gen_kwargs)
            text = str(self.tokenizer.decode(gen_ids[0].tolist(), skip_special_tokens=True)).strip()
            return {'text': text, 'elapsed_ms': round((time.perf_counter() - t0) * 1000.0, 2)}

        def inspect(self, latent_id, max_tokens=160):
            rec = self.latent_store.get(latent_id)
            if rec is None:
                raise KeyError(f'Unknown latent_id: {latent_id}')
            self.counts['inspects'] += 1
            out = self.generate(
                'Translate the attached latent representation into 3-6 concise plain-English bullet points preserving exact symbols and numbers.',
                [latent_id],
                'Translate this latent state into plain-English bullet points.',
                max_tokens=int(max_tokens),
            )
            return {'latent_id': latent_id, 'translated_text': out['text'], 'top_tokens': list(rec['top_tokens']), 'shape': list(rec['shape']), 'elapsed_ms': out['elapsed_ms']}

        def stats(self):
            return {
                'model': STATE.get('model_id'),
                'quant': STATE.get('quant'),
                'latent_count': len(self.latent_store),
                'total_vecs': sum(int(v['shape'][0]) for v in self.latent_store.values()),
                **self.counts,
            }

    def load_or_switch_model(target_model_id, quant_mode='auto'):
        t0 = time.monotonic()
        # Free previous model completely from VRAM first!
        for k in ('latent_engine', 'srv_backend', 'model', 'tokenizer'):
            STATE[k] = None
        for gname in ('model', 'tokenizer', 'qwen_backend', 'live_mind'):
            if gname in globals():
                globals()[gname] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        # Auto-select bf16 on >=36GB GPUs (A100-40GB/80GB) for <=16B models; 4-bit NF4 on T4/L4 or >=30B models
        if quant_mode == 'auto':
            is_large_30b = any(tag in target_model_id.lower() for tag in ('32b', '30b', '33b', '70b'))
            use_4bit = (vram_gb < 35.0) or is_large_30b
        else:
            use_4bit = (quant_mode == '4bit')

        # Shim legacy transformers v4 helpers removed in transformers v5 if remote code is ever invoked
        import transformers.utils.import_utils as _iutils
        for _fn in ('is_torch_fx_available', 'is_flash_attn_greater_or_equal_2_10'):
            if not hasattr(_iutils, _fn):
                setattr(_iutils, _fn, lambda *a, **kw: False)

        print(f'[switch_model] Loading {target_model_id} (vram={vram_gb:.1f}GB, use_4bit={use_4bit}, dtype={compute_dtype})...')
        try:
            tok = AutoTokenizer.from_pretrained(target_model_id, trust_remote_code=False)
        except Exception:
            tok = AutoTokenizer.from_pretrained(target_model_id, trust_remote_code=True)
        if getattr(tok, 'pad_token_id', None) is None and getattr(tok, 'eos_token_id', None) is not None:
            tok.pad_token = tok.eos_token
        base_kw = dict(device_map='auto')
        if use_4bit:
            base_kw['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            q_label = f'4bit-nf4-{str(compute_dtype).split(".")[-1]}'
        else:
            base_kw['dtype'] = compute_dtype
            q_label = str(compute_dtype).split('.')[-1]

        # Try native built-in Transformers v5 class FIRST (DeepseekV2ForCausalLM & Qwen2ForCausalLM are built into transformers v5!),
        # falling back to shimmed trust_remote_code=True only if needed.
        mdl = None
        for trust_rc in (False, True):
            kw = dict(base_kw, trust_remote_code=trust_rc)
            try:
                mdl = AutoModelForCausalLM.from_pretrained(target_model_id, **kw)
                print(f'[switch_model] Loaded via native={not trust_rc} class {type(mdl).__name__}')
                break
            except Exception as exc_first:
                if not trust_rc:
                    print(f'[switch_model] Native load note ({type(exc_first).__name__}: {exc_first}); trying shimmed remote code...')
                else:
                    raise
        mdl.eval()

        STATE['model'] = mdl
        STATE['tokenizer'] = tok
        STATE['model_id'] = target_model_id
        STATE['quant'] = q_label
        if 'QwenBackend' in globals():
            STATE['srv_backend'] = QwenBackend(model=mdl, tokenizer=tok, model_name=target_model_id, gpu_batch_size=8)
        STATE['latent_engine'] = ColabLatentServerEngine(mdl, tok)
        free_gb, total_gb = (torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0))
        info = {
            'status': 'ok',
            'model': target_model_id,
            'quant': q_label,
            'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            'vram_total_gb': round(total_gb / (1024 ** 3), 2),
            'vram_free_gb': round(free_gb / (1024 ** 3), 2),
            'load_sec': round(time.monotonic() - t0, 2),
        }
        print(f'[switch_model] Ready: {info}')
        return info

    # Load Initial Model (DeepSeek-Coder-V2-Lite-Instruct by default, freeing any old 7B model first!)
    load_or_switch_model(INITIAL_MODEL_ID, quant_mode='auto')

    def _complete_direct(sys_p, usr_p, max_tokens=512):
        tok = STATE['tokenizer']
        mdl = STATE['model']
        msgs = []
        if sys_p:
            msgs.append({'role': 'system', 'content': sys_p})
        msgs.append({'role': 'user', 'content': usr_p})
        try:
            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt_str = f'{sys_p}\n\n{usr_p}\n'
        enc = tok(prompt_str, return_tensors='pt').to(STATE['latent_engine']._model_device())
        pad_id = getattr(tok, 'pad_token_id', None) or getattr(tok, 'eos_token_id', 0) or 0
        with torch.no_grad():
            try:
                out_ids = mdl.generate(**enc, max_new_tokens=int(max_tokens), do_sample=False, pad_token_id=int(pad_id))
            except AttributeError:
                out_ids = mdl.generate(**enc, max_new_tokens=int(max_tokens), do_sample=False, pad_token_id=int(pad_id), use_cache=False)
        new_ids = out_ids[0, enc['input_ids'].shape[1] :]
        return str(tok.decode(new_ids, skip_special_tokens=True)).strip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authed(self):
            return self.headers.get('Authorization') == f'Bearer {TUNNEL_BRIDGE_AUTH}'

        def do_GET(self):
            if self.path == '/health':
                free_gb, total_gb = (torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0))
                self._send_json(200, {
                    'status': 'ok',
                    'model': STATE['model_id'],
                    'quant': STATE['quant'],
                    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                    'vram_total_gb': round(total_gb / (1024 ** 3), 2),
                    'vram_free_gb': round(free_gb / (1024 ** 3), 2),
                    'latent_v1': True,
                    'hot_swap_v1': True,
                })
            else:
                self._send_json(404, {'error': 'not found'})

        def do_POST(self):
            if not self._authed():
                self._send_json(401, {'error': 'unauthorized'})
                return
            length = int(self.headers.get('Content-Length', '0'))
            payload = json.loads(self.rfile.read(length).decode('utf-8')) if length > 0 else {}
            try:
                if self.path == '/v1/admin/switch_model':
                    req_model = str(payload.get('model_id') or '').strip()
                    req_quant = str(payload.get('quant', 'auto') or 'auto').strip()
                    if not req_model:
                        self._send_json(400, {'error': 'model_id required'})
                        return
                    with GPU_LOCK:
                        info = load_or_switch_model(req_model, quant_mode=req_quant)
                    self._send_json(200, info)
                elif self.path == '/v1/admin/clear_latents':
                    with GPU_LOCK:
                        STATE['latent_engine'].latent_store.clear()
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    self._send_json(200, {'status': 'cleared'})
                elif self.path == '/v1/chat/completions':
                    msgs = payload.get('messages', [])
                    sys_p = '\n'.join(m.get('content', '') for m in msgs if m.get('role') == 'system')
                    usr_p = '\n'.join(m.get('content', '') for m in msgs if m.get('role') != 'system')
                    with GPU_LOCK:
                        text = _complete_direct(sys_p, usr_p, payload.get('max_tokens', 512))
                    self._send_json(200, {'choices': [{'message': {'role': 'assistant', 'content': text}}]})
                elif self.path == '/v1/batch_chat_completions':
                    outs = []
                    with GPU_LOCK:
                        for req in payload.get('requests', []):
                            msgs = req.get('messages', [])
                            sys_p = '\n'.join(m.get('content', '') for m in msgs if m.get('role') == 'system')
                            usr_p = '\n'.join(m.get('content', '') for m in msgs if m.get('role') != 'system')
                            outs.append(_complete_direct(sys_p, usr_p, int(req.get('max_tokens', 512))))
                    self._send_json(200, {'outputs': outs})
                elif self.path == '/v1/latent/encode_batch':
                    with GPU_LOCK:
                        latents = STATE['latent_engine'].encode_batch(payload.get('items', []), max_vecs=int(payload.get('max_vecs', 128)))
                    self._send_json(200, {'latents': latents})
                elif self.path == '/v1/latent/mix_batch':
                    with GPU_LOCK:
                        latents = STATE['latent_engine'].mix_batch(payload.get('ops', []))
                    self._send_json(200, {'latents': latents})
                elif self.path == '/v1/latent/generate':
                    with GPU_LOCK:
                        res = STATE['latent_engine'].generate(
                            payload.get('system', ''),
                            payload.get('latent_ids', []),
                            payload.get('prompt', ''),
                            max_tokens=int(payload.get('max_tokens', 1400)),
                        )
                    self._send_json(200, res)
                elif self.path == '/v1/latent/inspect':
                    with GPU_LOCK:
                        res = STATE['latent_engine'].inspect(str(payload.get('latent_id', '')), max_tokens=int(payload.get('max_tokens', 160)))
                    self._send_json(200, res)
                elif self.path == '/v1/latent/stats':
                    self._send_json(200, STATE['latent_engine'].stats())
                else:
                    self._send_json(404, {'error': 'not found'})
            except KeyError as exc:
                self._send_json(404, {'error': str(exc)})
            except Exception as exc:
                import traceback
                self._send_json(500, {'error': f'{type(exc).__name__}: {exc}', 'trace': traceback.format_exc()[-1200:]})

    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    httpd = _ReuseHTTPServer(('127.0.0.1', 0), Handler)
    srv_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    cf = subprocess.Popen(
        ['cloudflared', 'tunnel', '--url', f'http://127.0.0.1:{srv_port}', '--no-autoupdate'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    tunnel_url = None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and cf.stdout is not None:
        line = cf.stdout.readline()
        if not line:
            break
        m = re.search(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', line)
        if m:
            tunnel_url = m.group(0)
            break
    if not tunnel_url:
        cf.terminate()
        httpd.shutdown()
        raise RuntimeError('Failed to obtain trycloudflare.com URL within 30s')

    printed_ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f'PASTE THIS URL + TOKEN TO @host-vc: {tunnel_url}  (Bridge auth: {TUNNEL_BRIDGE_AUTH}) [printed {printed_ts}]')
    print('Keep this cell running while @host-vc runs Models #2 -> #1 -> #3 automatically (interrupt cell to stop).')
    try:
        cf.wait()
    except KeyboardInterrupt:
        pass
    finally:
        cf.terminate()
        httpd.shutdown()
else:
    print('Tunnel skipped (START_OPENAI_TUNNEL=False).')
