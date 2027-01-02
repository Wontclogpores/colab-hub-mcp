export interface BootstrapDriveFolders {
  root: string;
  inbox: string;
  outputs: string;
  cache: string;
  corpora: string;
  models: string;
  custom_modules: string;
  job_output: string;
}

export interface BootstrapConfig {
  job_id: string;
  job_secret: string;
  worker_base_url: string;
  recipe: string;
  params: Record<string, unknown>;
  drive_input: string | null;
  drive_inputs?: string[];
  drive_folder_ids: BootstrapDriveFolders;
  resume_from_checkpoint: boolean;
  max_runtime_sec: number;
  cache_hf_to_drive: boolean;
  recipe_repo_raw_url: string;
  sentry_dsn?: string;
  gpu_profile?: string;
}

function utf8ToBase64(input: string): string {
  const bytes = new TextEncoder().encode(input);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function pyQuote(s: string): string {
  return JSON.stringify(s);
}

export function buildBootstrapPython(
  config: BootstrapConfig,
  opts: { recipeRepoRawUrl: string; githubToken?: string }
): string {
  const baseUrl = opts.recipeRepoRawUrl.replace(/\/+$/, "");
  const cfgB64 = utf8ToBase64(JSON.stringify(config));
  const safeRecipe = config.recipe.replace(/[^a-z0-9_]/gi, "");
  const safeJobId = config.job_id.replace(/[^a-z0-9_-]/gi, "") || "job";
  const hasGh = Boolean(opts.githubToken && opts.githubToken.trim());

  const lines: string[] = [
    "import base64, os, signal, subprocess, sys, time, urllib.request",
    "try:",
    "    import fcntl",
    "except ImportError:",
    "    fcntl = None",
    "os.makedirs('/tmp/colab_hub/runner', exist_ok=True)",
    "os.makedirs('/tmp/colab_hub/recipes/constraints', exist_ok=True)",
    "os.makedirs('/tmp/colab_hub_logs', exist_ok=True)",
    "_lock_f = open('/tmp/colab_bootstrap.lock', 'w', encoding='utf-8')",
    "if fcntl is not None:",
    "    fcntl.flock(_lock_f.fileno(), fcntl.LOCK_EX)",
    "# Single-instance runner guard: skip duplicate bootstrap for same job_id or stop leftover runner on reused VM",
    "_pid_path = '/tmp/colab_runner.pid'",
    "_jid_path = '/tmp/colab_runner.job_id'",
    `_CUR_JOB_ID = ${pyQuote(config.job_id)}`,
    "_same_job_alive = False",
    "if os.path.exists(_pid_path) and os.path.exists(_jid_path):",
    "    try:",
    "        _old_pid = int(open(_pid_path, 'r', encoding='utf-8').read().strip())",
    "        _old_jid = open(_jid_path, 'r', encoding='utf-8').read().strip()",
    "        if _old_pid > 0 and _old_jid == _CUR_JOB_ID:",
    "            os.kill(_old_pid, 0)",
    "            _same_job_alive = True",
    "    except Exception:",
    "        _same_job_alive = False",
    "if _same_job_alive:",
    "    print('BOOTSTRAP_OK')",
    "    if fcntl is not None:",
    "        fcntl.flock(_lock_f.fileno(), fcntl.LOCK_UN)",
    "    _lock_f.close()",
    "    sys.exit(0)",
    "if os.path.exists(_pid_path):",
    "    try:",
    "        _old_pid = int(open(_pid_path, 'r', encoding='utf-8').read().strip())",
    "        if _old_pid > 0 and _old_pid != os.getpid():",
    "            try:",
    "                if hasattr(os, 'killpg'):",
    "                    os.killpg(os.getpgid(_old_pid), signal.SIGTERM)",
    "                else:",
    "                    os.kill(_old_pid, signal.SIGTERM)",
    "            except Exception:",
    "                pass",
    "            for _ in range(15):",
    "                try:",
    "                    os.kill(_old_pid, 0)",
    "                    time.sleep(0.2)",
    "                except Exception:",
    "                    break",
    "            else:",
    "                try:",
    "                    if hasattr(os, 'killpg'):",
    "                        os.killpg(os.getpgid(_old_pid), signal.SIGKILL)",
    "                    else:",
    "                        os.kill(_old_pid, signal.SIGKILL)",
    "                except Exception:",
    "                    pass",
    "    except Exception:",
    "        pass",
    "    try:",
    "        os.unlink(_pid_path)",
    "    except OSError:",
    "        pass",
    "    try:",
    "        os.unlink(_jid_path)",
    "    except OSError:",
    "        pass",
    "# Sweep any stale /tmp/job_config*.json from prior aborted runs before writing per-job config",
    "for _fn in os.listdir('/tmp'):",
    "    if _fn == 'job_config.json' or (_fn.startswith('job_config_') and _fn.endswith('.json')):",
    "        try:",
    "            os.unlink(os.path.join('/tmp', _fn))",
    "        except OSError:",
    "            pass",
    `_CFG_B64 = "${cfgB64}"`,
    `_cfg_path = '/tmp/job_config_${safeJobId}.json'`,
    "with open(_cfg_path, 'wb') as _f:",
    "    _f.write(base64.b64decode(_CFG_B64))",
    `_BASE = ${pyQuote(baseUrl)}`,
    `_CB = ${pyQuote(safeJobId)}`,
  ];

  if (hasGh) {
    lines.push(`_gh_tok = ${pyQuote(opts.githubToken!)}`);
  }

  // Resolve branch ref to immutable commit SHA once per job to bypass raw.githubusercontent.com 5-min Fastly CDN cache
  lines.push("if _BASE.startswith('https://raw.githubusercontent.com/'):");
  lines.push("    _bparts = _BASE.replace('https://raw.githubusercontent.com/', '').split('/')");
  lines.push("    if len(_bparts) >= 3:");
  lines.push("        _bref = '/'.join(_bparts[2:])");
  lines.push("        _sha_url = f'https://api.github.com/repos/{_bparts[0]}/{_bparts[1]}/commits/{_bref}'");
  lines.push(
    hasGh
      ? "        _sha_hdrs = {'Accept': 'application/vnd.github.sha', 'User-Agent': 'colab-hub-mcp', 'Cache-Control': 'no-cache', 'Authorization': f'Bearer {_gh_tok}'}"
      : "        _sha_hdrs = {'Accept': 'application/vnd.github.sha', 'User-Agent': 'colab-hub-mcp', 'Cache-Control': 'no-cache'}"
  );
  lines.push("        try:");
  lines.push("            with urllib.request.urlopen(urllib.request.Request(_sha_url, headers=_sha_hdrs), timeout=8) as _sr:");
  lines.push("                _sha = _sr.read().decode('utf-8', 'ignore').strip()");
  lines.push("            if len(_sha) >= 7 and all(_c in '0123456789abcdefABCDEF' for _c in _sha):");
  lines.push("                _BASE = f'https://raw.githubusercontent.com/{_bparts[0]}/{_bparts[1]}/{_sha}'");
  lines.push("        except Exception:");
  lines.push("            pass");

  if (hasGh) {
    lines.push("def _dl(rel, dst, optional=False):");
    lines.push("    urls = [f'{_BASE}/{rel}?cb={_CB}']");
    lines.push("    if _BASE.startswith('https://raw.githubusercontent.com/'):");
    lines.push("        _parts = _BASE.replace('https://raw.githubusercontent.com/', '').split('/')");
    lines.push("        if len(_parts) >= 3:");
    lines.push("            _ref = '/'.join(_parts[2:])");
    lines.push("            urls.insert(0, f'https://api.github.com/repos/{_parts[0]}/{_parts[1]}/contents/{rel}?ref={_ref}')");
    lines.push("    last_err = None");
    lines.push("    for u in urls:");
    lines.push("        hdrs = {'Authorization': f'Bearer {_gh_tok}', 'User-Agent': 'colab-hub-mcp', 'Cache-Control': 'no-cache', 'Pragma': 'no-cache'}");
    lines.push("        if 'api.github.com' in u: hdrs['Accept'] = 'application/vnd.github.raw+json'");
    lines.push("        try:");
    lines.push("            with urllib.request.urlopen(urllib.request.Request(u, headers=hdrs), timeout=20) as r, open(dst, 'wb') as out:");
    lines.push("                out.write(r.read())");
    lines.push("            return");
    lines.push("        except Exception as _e:");
    lines.push("            last_err = _e");
    lines.push("    if not optional and last_err is not None: raise last_err");
  } else {
    lines.push("def _dl(rel, dst, optional=False):");
    lines.push("    _hdrs = {'User-Agent': 'colab-hub-mcp', 'Cache-Control': 'no-cache', 'Pragma': 'no-cache'}");
    lines.push("    try:");
    lines.push("        with urllib.request.urlopen(urllib.request.Request(f'{_BASE}/{rel}?cb={_CB}', headers=_hdrs), timeout=20) as r, open(dst, 'wb') as out:");
    lines.push("            out.write(r.read())");
    lines.push("    except Exception:");
    lines.push("        if not optional: raise");
  }

  lines.push("_dl('runner/colab_runner.py', '/tmp/colab_hub/runner/colab_runner.py')");
  lines.push("_dl('runner/drive_io.py', '/tmp/colab_hub/runner/drive_io.py')");
  lines.push("_dl('runner/uv_env.py', '/tmp/colab_hub/runner/uv_env.py')");
  lines.push("_dl('runner/reporting.py', '/tmp/colab_hub/runner/reporting.py')");
  lines.push("_dl('runner/corpus_loader.py', '/tmp/colab_hub/runner/corpus_loader.py')");
  lines.push("_dl('runner/arabic_text.py', '/tmp/colab_hub/runner/arabic_text.py')");
  lines.push("_dl('runner/corpus_utils.py', '/tmp/colab_hub/runner/corpus_utils.py')");
  lines.push("_dl('runner/plot_utils.py', '/tmp/colab_hub/runner/plot_utils.py')");
  lines.push(`_dl('recipes/${safeRecipe}.py', '/tmp/colab_hub/recipes/${safeRecipe}.py')`);
  lines.push("_dl('recipes/constraints/common.txt', '/tmp/colab_hub/recipes/constraints/common.txt', optional=True)");
  lines.push("_dl('recipes/constraints/ocr.txt', '/tmp/colab_hub/recipes/constraints/ocr.txt', optional=True)");
  lines.push("_dl('recipes/constraints/audio.txt', '/tmp/colab_hub/recipes/constraints/audio.txt', optional=True)");
  lines.push(`_dl('recipes/constraints/${safeRecipe}.txt', '/tmp/colab_hub/recipes/constraints/${safeRecipe}.txt', optional=True)`);
  if (safeRecipe === "ocr_pdf_to_drive" || safeRecipe === "bootstrap_hub") {
    lines.push("os.makedirs('/tmp/colab_hub/runner/workers', exist_ok=True)");
    lines.push("_dl('runner/workers/nuqta_ocr_worker.py', '/tmp/colab_hub/runner/workers/nuqta_ocr_worker.py')");
    lines.push(
      "_dl('recipes/constraints/ocr_waraqa.txt', '/tmp/colab_hub/recipes/constraints/ocr_waraqa.txt', optional=True)"
    );
    lines.push(
      "_dl('recipes/constraints/ocr_nuqta.txt', '/tmp/colab_hub/recipes/constraints/ocr_nuqta.txt', optional=True)"
    );
  }
  if (safeRecipe === "audio_lecture_pipeline") {
    lines.push("os.makedirs('/tmp/colab_hub/runner/workers', exist_ok=True)");
    lines.push("_dl('runner/workers/cohere_asr_worker.py', '/tmp/colab_hub/runner/workers/cohere_asr_worker.py')");
    lines.push(
      "_dl('recipes/constraints/audio_pyannote.txt', '/tmp/colab_hub/recipes/constraints/audio_pyannote.txt', optional=True)"
    );
  }
  if (safeRecipe === "obsidian_vault_builder") {
    lines.push("_dl('runner/obsidian_ingest.py', '/tmp/colab_hub/runner/obsidian_ingest.py')");
    lines.push("_dl('runner/obsidian_semantics.py', '/tmp/colab_hub/runner/obsidian_semantics.py')");
    lines.push("_dl('runner/obsidian_render.py', '/tmp/colab_hub/runner/obsidian_render.py')");
  }
  if (safeRecipe === "video_multimodal_intel") {
    lines.push("os.makedirs('/tmp/colab_hub/runner/workers', exist_ok=True)");
    lines.push("_dl('runner/workers/video_audio_worker.py', '/tmp/colab_hub/runner/workers/video_audio_worker.py')");
    lines.push("_dl('runner/workers/video_vision_worker.py', '/tmp/colab_hub/runner/workers/video_vision_worker.py')");
    lines.push("_dl('runner/workers/video_omni_worker.py', '/tmp/colab_hub/runner/workers/video_omni_worker.py')");
    if (
      typeof config.params?.visual_mode === "string" &&
      config.params.visual_mode.trim().toLowerCase() === "omni"
    ) {
      lines.push(
        "_dl('recipes/constraints/video_multimodal_omni.txt', '/tmp/colab_hub/recipes/constraints/video_multimodal_omni.txt', optional=True)"
      );
    }
  }

  if (
    safeRecipe === "lab_vllm_linguistic_miner" ||
    safeRecipe === "lab_balaghah_rhetoric" ||
    safeRecipe === "lab_tahqiq_stemma" ||
    safeRecipe === "bootstrap_hub"
  ) {
    lines.push("os.makedirs('/tmp/colab_hub/runner/workers', exist_ok=True)");
    lines.push("_dl('runner/workers/vllm_batch_worker.py', '/tmp/colab_hub/runner/workers/vllm_batch_worker.py')");
    lines.push("_dl('recipes/constraints/vllm.txt', '/tmp/colab_hub/recipes/constraints/vllm.txt', optional=True)");
  }

  if (safeRecipe === "hyperframes_render" || safeRecipe === "bootstrap_hub") {
    lines.push("_dl('runner/node_env.py', '/tmp/colab_hub/runner/node_env.py')");
  }
  if (safeRecipe === "hyperframes_render") {
    lines.push("os.makedirs('/tmp/colab_hub/runner/workers', exist_ok=True)");
    lines.push("_dl('runner/workers/fireredtts3_worker.py', '/tmp/colab_hub/runner/workers/fireredtts3_worker.py')");
    lines.push("_dl('runner/workers/ace_step_bgm_worker.py', '/tmp/colab_hub/runner/workers/ace_step_bgm_worker.py')");
    lines.push(
      "_dl('recipes/constraints/hyperframes_ace_step.txt', '/tmp/colab_hub/recipes/constraints/hyperframes_ace_step.txt', optional=True)"
    );
  }

  if (hasGh) {
    lines.push("del _gh_tok");
  }

  if (config.sentry_dsn?.trim()) {
    lines.push("try:");
    lines.push("    import sentry_sdk");
    lines.push("except ImportError:");
    lines.push("    subprocess.run(['python3', '-m', 'pip', 'install', '-q', 'sentry-sdk'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)");
  }

  lines.push("del _CFG_B64");
  if (config.gpu_profile?.trim().toLowerCase() === "t4") {
    lines.push("os.environ['OMP_NUM_THREADS'] = '2'");
    lines.push("os.environ['MKL_NUM_THREADS'] = '2'");
    lines.push("os.environ['OPENBLAS_NUM_THREADS'] = '2'");
  }
  lines.push(`_log_path = '/tmp/colab_hub_logs/${safeJobId}.log'`);
  lines.push("try:");
  lines.push("    _old_logs = sorted((os.path.join('/tmp/colab_hub_logs', _n) for _n in os.listdir('/tmp/colab_hub_logs') if _n.endswith('.log')), key=lambda _p: os.path.getmtime(_p))");
  lines.push("    for _stale_log in _old_logs[:-20]:");
  lines.push("        try:");
  lines.push("            os.unlink(_stale_log)");
  lines.push("        except OSError:");
  lines.push("            pass");
  lines.push("except Exception:");
  lines.push("    pass");
  lines.push("_log = open(_log_path, 'w', encoding='utf-8')");
  lines.push("try:");
  lines.push("    if os.path.lexists('/tmp/job.log'): os.unlink('/tmp/job.log')");
  lines.push("    os.symlink(_log_path, '/tmp/job.log')");
  lines.push("except Exception:");
  lines.push("    pass");
  lines.push(`_job_cwd = '/tmp/colab_hub_jobs/${safeJobId}'`);
  lines.push("os.makedirs(_job_cwd, exist_ok=True)");
  lines.push("with open(_jid_path, 'w', encoding='utf-8') as _jf:");
  lines.push("    _jf.write(_CUR_JOB_ID)");
  lines.push("_proc_env = dict(os.environ)");
  lines.push("_proc_env['COLAB_HUB_JOB_CONFIG'] = _cfg_path");
  lines.push("_proc = subprocess.Popen(['python3', '/tmp/colab_hub/runner/colab_runner.py'], start_new_session=True, cwd=_job_cwd, env=_proc_env, stdout=_log, stderr=subprocess.STDOUT)");
  lines.push("with open(_pid_path, 'w', encoding='utf-8') as _pf:");
  lines.push("    _pf.write(str(_proc.pid))");
  lines.push("if fcntl is not None:");
  lines.push("    fcntl.flock(_lock_f.fileno(), fcntl.LOCK_UN)");
  lines.push("_lock_f.close()");
  lines.push("print('BOOTSTRAP_OK')");

  return lines.join("\n");
}
