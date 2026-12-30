import { useEffect, useState } from "react";
import { Lock, RefreshCw, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Collapsible } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { engineLabel } from "@/lib/command";
import { fetchTemplate, modelIsLive, postHubDelete } from "@/lib/edge-api";
import { FLAG_DEFS, flagsDirty, flagsFor, type EngineKind, type FlagDef } from "@/lib/flags";
import { flagKey, formatContext, loadTarget, modelOrigin, type ModelRec } from "@/lib/models";
import { useStudio } from "@/lib/studio-store";
import { cn } from "@/lib/utils";

const SEE_ENDPOINT = " See Endpoint for a ready-to-paste request.";

const SPECIAL_BLURB: Partial<Record<EngineKind, string>> = {
  embed: " This model creates embeddings, not chat replies." + SEE_ENDPOINT,
  tts: " This model turns text into speech." + SEE_ENDPOINT,
  stt: " This model turns audio into text." + SEE_ENDPOINT,
  audio: " This model answers questions about audio it is given." + SEE_ENDPOINT,
  rerank: " This model ranks documents against a query." + SEE_ENDPOINT,
  image: " This model generates images." + SEE_ENDPOINT,
};

/** "2048 blocks × 16 tokens ≈ 32k tokens." — computed from the live slider values. */
function apcCapacity(blocks: number, blockSize: number): string {
  const tokens = Math.max(0, Math.round(blocks * blockSize));
  const approx =
    tokens >= 1024
      ? ` ≈ ${Math.round(tokens / 1024)}k tokens`
      : tokens > 0
        ? ` ≈ ${tokens} tokens`
        : "";
  return `${blocks.toLocaleString("en-US")} blocks × ${blockSize} tokens = ${tokens.toLocaleString("en-US")} tokens${approx}.`;
}

export function FlagPanel() {
  const model = useStudio((s) => s.selected());
  const models = useStudio((s) => s.models);
  const flags = useStudio((s) => s.flags);
  const served = useStudio((s) => s.served);
  const engineFeatures = useStudio((s) => s.engineFeatures);
  const setFlag = useStudio((s) => s.setFlag);
  const resetFlags = useStudio((s) => s.resetFlags);
  const reloadServe = useStudio((s) => s.reloadServe);
  const [busy, setBusy] = useState(false);

  if (!model) {
    return <p className="text-sm text-muted-foreground">Pick a model in the sidebar, or add a folder to watch.</p>;
  }

  const features = engineFeatures[model.engine];
  const featureOk = (def: FlagDef) => !def.feature || (features ?? []).includes(def.feature);
  const visible = flagsFor(model.engine, false).filter(featureOk);
  const extra = flagsFor(model.engine, true).filter(featureOk);
  const inGroup = (group: FlagDef["group"]) => [...visible, ...extra].filter((d) => d.group === group);
  const samplingDefs = inGroup("sampling");
  const thinkingDefs = inGroup("thinking");
  const cacheDefs = inGroup("cache");
  const performanceDefs = inGroup("performance");
  const miscDefs = inGroup("misc");
  const live = modelIsLive(served, model);
  const loaded = served.find((row) => modelIsLive([row], model));
  const dirty = Boolean(live && flagsDirty(model.engine, flags, loaded?.flags, features));
  const apcHidden = model.engine === "vlm" && Array.isArray(features) && !features.includes("apc");

  return (
    <div className="mx-auto w-full max-w-3xl space-y-3">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-medium tracking-tight">Engine switches</h2>
          <p className="mt-1 max-w-lg text-sm text-muted-foreground">
            Settings for {model.name}, saved automatically.
            {formatContext(model.context) ? ` Context window ${formatContext(model.context)}.` : ""}
            {SPECIAL_BLURB[model.engine]
              ? SPECIAL_BLURB[model.engine]
              : live
                ? dirty
                  ? " Reload to apply your changes."
                  : ""
                : " Serve the model to use it."}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {dirty ? (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  await reloadServe();
                } finally {
                  setBusy(false);
                }
              }}
            >
              <RefreshCw className={busy ? "animate-spin" : undefined} />
              Reload model
            </Button>
          ) : null}
          <Button type="button" variant="ghost" size="sm" onClick={resetFlags}>
            <RotateCcw />
            Reset
          </Button>
        </div>
      </div>
      {model.engine === "lm" || model.engine === "vlm" ? (
        <Collapsible
          title="Playground"
          hint="These settings only affect the Playground. Client requests must set their own settings."
        >
          <PlaygroundSampling engine={model.engine} hasReason={Boolean(model.features?.reason)} apcHidden={apcHidden} />
        </Collapsible>
      ) : null}
      <Collapsible
        title="Engine"
        hint={`Detected ${engineLabel(model.detectedEngine ?? model.engine)} from the model files. Change this only if the model misbehaves.`}
      >
        <EngineBubble />
      </Collapsible>
      {samplingDefs.length ? (
        <Collapsible
          title="Sampling"
          hint="Defaults used when a client request does not set its own sampling settings."
        >
          <FlagGrid defs={samplingDefs} values={flags} onChange={setFlag} models={models} current={model} />
        </Collapsible>
      ) : null}
      {thinkingDefs.length ? (
        <Collapsible title="Thinking" hint="How reasoning models expose and spend their thinking.">
          <FlagGrid defs={thinkingDefs} values={flags} onChange={setFlag} models={models} current={model} />
        </Collapsible>
      ) : null}
      {cacheDefs.length ? (
        <Collapsible
          title="Cache"
          hint={
            model.engine === "vlm"
              ? "Prefix caching keeps reused prompt prefixes in memory across requests."
              : "How many conversations stay cached between requests."
          }
          footer={<CacheFooter engine={model.engine} />}
        >
          <FlagGrid defs={cacheDefs} values={flags} onChange={setFlag} models={models} current={model} />
        </Collapsible>
      ) : null}
      {model.engine === "lm" ? (
        <Collapsible
          title="Prompt Templates"
          hint="Jinja chat templates: override the model's own template or pull one from Hugging Face."
        >
          <TemplateBubble />
        </Collapsible>
      ) : null}
      {model.engine === "lm" || model.engine === "vlm" ? (
        <Collapsible
          title="Masking"
          hint={
            <>
              Swap text in replies, one <span className="font-mono text-foreground">{"{old : new}"}</span> pair per line.
            </>
          }
        >
          <TokenReplaceBubble />
        </Collapsible>
      ) : null}
      {performanceDefs.length ? (
        <Collapsible
          title="Performance"
          hint="Throughput, speculative decoding and LoRA adapters."
        >
          <FlagGrid defs={performanceDefs} values={flags} onChange={setFlag} models={models} current={model} />
        </Collapsible>
      ) : null}
      {miscDefs.length ? (
        <Collapsible title="Miscellaneous" hint="Everything else.">
          <FlagGrid defs={miscDefs} values={flags} onChange={setFlag} models={models} current={model} />
        </Collapsible>
      ) : null}
      <DeleteModelBubble />
    </div>
  );
}

/**
 * Live summary at the bottom of the Cache bubble. Recomputes from the current
 * slider values: vlm shows the prefix-cache pool capacity (blocks × block
 * size), lm shows how many conversations the prompt cache keeps.
 */
function CacheFooter({ engine }: { engine: EngineKind }) {
  const flags = useStudio((s) => s.flags);
  return (
    <p className="mt-4 rounded-xl bg-secondary px-3 py-2.5 text-xs text-muted-foreground">
      {engine === "vlm" ? (
        <>
          <span className="font-medium text-foreground">Prefix cache capacity:</span>{" "}
          {apcCapacity(Number(flags.apcCacheBlocks ?? 2048), Number(flags.apcBlockSize ?? 16))}
          {(flags.apcEnabled ?? false) === true
            ? " Enabled on the next Serve or Reload."
            : " Enable Prefix cache to use it."}
        </>
      ) : (
        <>
          <span className="font-medium text-foreground">Prompt cache:</span>{" "}
          {Number(flags.promptCacheSize ?? 10)} conversations kept across requests. Applies with Reload.
        </>
      )}
    </p>
  );
}

const EFFORT_OPTIONS = [
  { value: "", label: "Model default" },
  { value: "low", label: "Low" },
  { value: "high", label: "High" },
  { value: "max", label: "Max" },
];

function PlaygroundSampling({
  engine,
  hasReason,
  apcHidden,
}: {
  engine: EngineKind;
  hasReason: boolean;
  apcHidden?: boolean;
}) {
  const flags = useStudio((s) => s.flags);
  const setFlag = useStudio((s) => s.setFlag);
  const temp = Number(flags.temp ?? 0);
  const topP = Number(flags.topP ?? 1);
  const effort = String(flags.reasoningEffort ?? "");

  return (
    <>
      {engine === "vlm" && apcHidden ? (
        <p className="max-w-lg text-sm text-muted-foreground">
          Prompt caching (APC) needs a newer mlx-vlm — the installed engine does not advertise it.
          Overlay the engine with <span className="font-mono text-foreground">mlx-edge build vlm</span>,
          then restart Edge to get the Prefix cache switches.
        </p>
      ) : null}
      {engine === "vlm" ? (
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <Label htmlFor="playground-temp">Temperature</Label>
              <span className="font-mono text-xs text-muted-foreground tabular-nums">{temp}</span>
            </div>
            <Slider
              id="playground-temp"
              min={0}
              max={2}
              step={0.05}
              value={[temp]}
              onValueChange={([next]) => setFlag("temp", next ?? 0)}
            />
          </div>
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <Label htmlFor="playground-top-p">Top-p</Label>
              <span className="font-mono text-xs text-muted-foreground tabular-nums">{topP}</span>
            </div>
            <Slider
              id="playground-top-p"
              min={0}
              max={1}
              step={0.01}
              value={[topP]}
              onValueChange={([next]) => setFlag("topP", next ?? 1)}
            />
          </div>
        </div>
      ) : null}
      {hasReason ? (
        <div className="space-y-2">
          <Label htmlFor="reasoningEffort">Reasoning effort</Label>
          <select
            id="reasoningEffort"
            className="flex h-11 w-full rounded-md border border-input bg-card px-3 text-sm"
            value={effort}
            onChange={(e) => setFlag("reasoningEffort", e.target.value)}
          >
            {EFFORT_OPTIONS.map((opt) => (
              <option key={opt.value || "default"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <p className="text-xs text-muted-foreground">Reasoning depth for Playground replies.</p>
        </div>
      ) : null}
    </>
  );
}

function EngineBubble() {
  const model = useStudio((s) => s.selected());
  const engineByModel = useStudio((s) => s.engineByModel);
  const setEngineOverride = useStudio((s) => s.setEngineOverride);

  if (!model) return null;
  const detected = model.detectedEngine ?? model.engine;
  const override = engineByModel[flagKey(model)];
  const options: { value: EngineKind | null; label: string }[] = [
    { value: null, label: `Auto (${engineLabel(detected)})` },
    { value: "lm", label: "mlx-lm" },
    { value: "vlm", label: "mlx-vlm" },
    { value: "embed", label: "embed" },
    { value: "tts", label: "tts" },
    { value: "stt", label: "stt" },
    { value: "audio", label: "audio" },
    { value: "rerank", label: "rerank" },
    { value: "image", label: "image" },
  ];

  return (
    <div className="flex flex-wrap gap-1.5" role="radiogroup" aria-label="Engine">
        {options.map((opt) => {
          const selected = opt.value === null ? !override : override === opt.value;
          return (
            <button
              key={opt.label}
              type="button"
              role="radio"
              aria-checked={selected}
              className={cn(
                "h-9 rounded-lg px-3 text-sm font-medium transition-colors",
                selected
                  ? "bg-primary text-primary-foreground"
                  : "bg-secondary text-muted-foreground hover:text-foreground",
              )}
              onClick={() => setEngineOverride(opt.value)}
            >
              {opt.label}
            </button>
          );
        })}
    </div>
  );
}

function TemplateBubble() {
  const model = useStudio((s) => s.selected());
  const models = useStudio((s) => s.models);
  const flags = useStudio((s) => s.flags);
  const setFlag = useStudio((s) => s.setFlag);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  if (!model) return null;
  const bundled = Boolean(model.hasChatTemplate);
  const override = String(flags.chatTemplate || "").trim();
  const argsDef = FLAG_DEFS.find((d) => d.key === "chatTemplateArgs");

  async function pull() {
    if (!model) return;
    setBusy(true);
    setNote(null);
    try {
      const info = await fetchTemplate({ model: loadTarget(model), repo: model.repo });
      if (!info.chat_template) {
        setNote("No template found on Hugging Face. Paste one below, then Reload.");
        return;
      }
      setFlag("chatTemplate", info.chat_template);
      setNote(info.bundled ? "Using the model's own template." : `Loaded from ${info.source || "Hugging Face"}. Reload to apply.`);
    } catch (err) {
      setNote(err instanceof Error ? err.message : "Fetch failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="max-w-lg text-sm text-muted-foreground">
          {bundled
            ? "This model ships with its own chat template."
            : "This model has no chat template — Edge fetches one from Hugging Face on Serve."}
        </p>
        <Button type="button" variant="secondary" size="sm" disabled={busy} onClick={() => void pull()}>
          {busy ? "Pulling…" : "Pull from Hugging Face"}
        </Button>
      </div>
      {note ? <p className="text-xs text-ok">{note}</p> : null}
      <div className="space-y-2">
        <Label htmlFor="chatTemplate">Custom template</Label>
        <Textarea
          id="chatTemplate"
          value={String(flags.chatTemplate || "")}
          onChange={(e) => setFlag("chatTemplate", e.target.value)}
          placeholder="Leave empty to use the model's own template."
          className="min-h-28 font-mono text-xs"
        />
      </div>
      <div className="flex items-center justify-between gap-3">
        <div>
          <Label htmlFor="useDefaultChatTemplate" className="text-foreground">
            Default chat template
          </Label>
          <p className="mt-1 text-xs text-muted-foreground">Use the built-in template instead of the override.</p>
        </div>
        <Switch
          id="useDefaultChatTemplate"
          checked={Boolean(flags.useDefaultChatTemplate)}
          onCheckedChange={(checked) => setFlag("useDefaultChatTemplate", checked)}
        />
      </div>
      {argsDef ? (
        <FlagField
          def={argsDef}
          value={flags.chatTemplateArgs ?? argsDef.default}
          onChange={setFlag}
          models={models}
          current={model}
        />
      ) : null}
      {override ? (
        <p className="text-xs text-muted-foreground">{override.length.toLocaleString("en-US")} characters · Reload to apply</p>
      ) : null}
    </>
  );
}

function TokenReplaceBubble() {
  const flags = useStudio((s) => s.flags);
  const setFlag = useStudio((s) => s.setFlag);
  return (
    <>
      <div className="space-y-2">
        <Label htmlFor="replaceReasoning">Reasoning</Label>
        <Textarea
          id="replaceReasoning"
          value={String(flags.replaceReasoning || "")}
          onChange={(e) => setFlag("replaceReasoning", e.target.value)}
          placeholder={"{old : new}"}
          className="min-h-20 font-mono text-xs"
        />
      </div>
      <div className="space-y-2">
        <Label htmlFor="replaceResponse">Response</Label>
        <Textarea
          id="replaceResponse"
          value={String(flags.replaceResponse || "")}
          onChange={(e) => setFlag("replaceResponse", e.target.value)}
          placeholder={"{old : new}"}
          className="min-h-20 font-mono text-xs"
        />
      </div>
    </>
  );
}

function DeleteModelBubble() {
  const model = useStudio((s) => s.selected());
  const served = useStudio((s) => s.served);
  const lockedByModel = useStudio((s) => s.lockedByModel);
  const setModelLocked = useStudio((s) => s.setModelLocked);
  const stopServe = useStudio((s) => s.stopServe);
  const scanWatchDirs = useStudio((s) => s.scanWatchDirs);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setConfirm(false);
  }, [model?.id]);

  if (!model) return null;
  const origin = modelOrigin(model);
  const live = modelIsLive(served, model);
  const locked = Boolean(lockedByModel[flagKey(model)]);

  async function remove() {
    if (!model || origin !== "huggingface" || locked) return;
    setBusy(true);
    try {
      if (live) await stopServe(model.id);
      await postHubDelete(model.repo);
      toast.success(`Deleted ${model.name}`);
      setConfirm(false);
      await scanWatchDirs();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Delete failed");
    } finally {
      setBusy(false);
    }
  }

  const copy =
    origin === "lmstudio"
      ? "Remove this model in LM Studio."
      : origin === "ollama"
        ? "Remove this model in Ollama."
        : origin === "huggingface"
          ? "Deletes the local files."
          : "Delete the folder on disk, then Rescan.";

  return (
    <>
      <div className="flex items-start justify-between gap-3">
        <p className="max-w-lg text-sm text-muted-foreground">{copy}</p>
        <div className="flex shrink-0 items-center gap-2 pt-0.5">
          <Lock className={cn("size-3.5", locked ? "text-foreground" : "text-muted-foreground")} />
          <Switch
            id="lock-delete"
            checked={locked}
            onCheckedChange={(checked) => {
              setConfirm(false);
              setModelLocked(checked);
            }}
            aria-label={locked ? "Unlock model" : "Lock model from deletion"}
          />
        </div>
      </div>
      {origin === "huggingface" ? (
        <div className="flex items-center gap-2">
          <Button
            type="button"
            variant={confirm && !locked ? "destructive" : "secondary"}
            size="sm"
            className="relative shrink-0"
            disabled={busy || locked}
            onClick={() => {
              if (locked) return;
              if (confirm) void remove();
              else setConfirm(true);
            }}
          >
            <span className={cn(locked && "opacity-30")}>{busy ? "Deleting…" : "Delete"}</span>
            {locked ? <Lock className="absolute inset-0 m-auto size-3.5" /> : null}
          </Button>
          {confirm && !locked ? (
            <Button type="button" variant="ghost" size="sm" className="shrink-0" disabled={busy} onClick={() => setConfirm(false)}>
              Cancel
            </Button>
          ) : null}
        </div>
      ) : null}
    </>
  );
}

function FlagGrid({
  defs,
  values,
  onChange,
  models,
  current,
}: {
  defs: FlagDef[];
  values: Record<string, string | number | boolean>;
  onChange: (key: string, value: string | number | boolean) => void;
  models: ModelRec[];
  current: ModelRec;
}) {
  return (
    <div className="grid gap-5 sm:grid-cols-2">
      {defs.map((def) => (
        <FlagField
          key={def.key}
          def={def}
          value={values[def.key] ?? def.default}
          onChange={onChange}
          models={models}
          current={current}
        />
      ))}
    </div>
  );
}

function draftChoices(models: ModelRec[], current: ModelRec, value: string) {
  const self = loadTarget(current);
  const rows = models
    .filter((m) => m.engine === "lm" || m.engine === "vlm")
    .filter((m) => loadTarget(m) !== self)
    .slice()
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" }));
  const opts = [
    { value: "", label: "None" },
    ...rows.map((m) => ({
      value: loadTarget(m),
      label: `${m.name} · ${m.engine}${m.quant && m.quant !== "local" ? ` · ${m.quant}` : ""}`,
    })),
  ];
  if (value && !opts.some((o) => o.value === value)) {
    opts.push({ value, label: value });
  }
  return opts;
}

function FlagField({
  def,
  value,
  onChange,
  models,
  current,
}: {
  def: FlagDef;
  value: string | number | boolean;
  onChange: (key: string, value: string | number | boolean) => void;
  models: ModelRec[];
  current: ModelRec;
}) {
  if (def.key === "draftModel") {
    const selected = String(value ?? "");
    const options = draftChoices(models, current, selected);
    return (
      <div className="space-y-2 sm:col-span-2">
        <Label htmlFor={def.key}>{def.label}</Label>
        <select
          id={def.key}
          className="flex h-11 w-full rounded-md border border-input bg-card px-3 text-sm"
          value={selected}
          onChange={(e) => onChange(def.key, e.target.value)}
        >
          {options.map((opt) => (
            <option key={opt.value || "none"} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-muted-foreground">{def.help}</p>
      </div>
    );
  }

  if (def.type === "bool") {
    return (
      <div className="flex items-center justify-between gap-3 rounded-xl border border-border bg-card px-3 py-3 sm:col-span-2">
        <div>
          <Label htmlFor={def.key} className="text-foreground">
            {def.label}
          </Label>
          <p className="mt-1 text-xs text-muted-foreground">{def.help}</p>
        </div>
        <Switch
          id={def.key}
          checked={Boolean(value)}
          onCheckedChange={(checked) => onChange(def.key, checked)}
        />
      </div>
    );
  }

  if (def.type === "select") {
    return (
      <div className="space-y-2">
        <Label htmlFor={def.key}>{def.label}</Label>
        <select
          id={def.key}
          className="flex h-11 w-full rounded-md border border-input bg-card px-3 text-sm"
          value={String(value)}
          onChange={(e) => onChange(def.key, e.target.value)}
        >
          {def.options?.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <p className="text-xs text-muted-foreground">{def.help}</p>
      </div>
    );
  }

  if (def.type === "number" && def.min != null && def.max != null && def.step != null && def.max <= 200) {
    const num = Number(value);
    return (
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor={def.key}>{def.label}</Label>
          <span className="font-mono text-xs text-muted-foreground tabular-nums">{num}</span>
        </div>
        <Slider
          id={def.key}
          min={def.min}
          max={def.max}
          step={def.step}
          value={[num]}
          onValueChange={([next]) => onChange(def.key, next ?? def.default)}
        />
        <p className="text-xs text-muted-foreground">{def.help}</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <Label htmlFor={def.key}>{def.label}</Label>
      <Input
        id={def.key}
        type={def.type === "number" ? "number" : "text"}
        min={def.min}
        max={def.max}
        step={def.step}
        value={String(value)}
        onChange={(e) =>
          onChange(def.key, def.type === "number" ? Number(e.target.value) : e.target.value)
        }
        className="h-11 font-mono text-sm"
      />
      <p className="text-xs text-muted-foreground">{def.help}</p>
    </div>
  );
}
