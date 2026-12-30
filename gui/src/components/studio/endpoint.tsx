import { Check, Copy } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { copyText } from "@/lib/clipboard";
import { engineLabel } from "@/lib/command";
import { publicName } from "@/lib/models";
import { useStudio } from "@/lib/studio-store";

export function EndpointPanel() {
  const served = useStudio((s) => s.served);
  const model = useStudio((s) => s.selected());
  const gateway = useStudio((s) => s.gateway);

  if (!model) return null;

  const base = gateway.url;
  const id = publicName(model);
  const embed = model.engine === "embed";
  const tts = model.engine === "tts";
  const stt = model.engine === "stt";
  const rerank = model.engine === "rerank";
  const image = model.engine === "image";

  return (
    <div className="mx-auto w-full max-w-3xl space-y-6">
      <div>
        <h2 className="text-lg font-medium tracking-tight">OpenAI endpoint</h2>
        <p className="mt-1 max-w-xl text-sm text-muted-foreground">
          Point any OpenAI-compatible app at{" "}
          <span className="font-mono font-medium text-foreground">{base}</span> and use the model name
          shown in the examples.
        </p>
      </div>
      {served.length ? (
        <ul className="space-y-1 text-sm text-ok">
          {served.map((m) => (
            <li key={m.repo}>
              loaded {m.repo} · {engineLabel(m.engine)}
            </li>
          ))}
        </ul>
      ) : (
        <p className="text-sm text-muted-foreground">
          Nothing loaded yet. Serving a model leaves the others running.
        </p>
      )}
      {embed ? (
        <CopyBlock
          label="curl embeddings"
          code={`curl ${base}/embeddings \\\n  -H 'content-type: application/json' \\\n  -d '{"model":"${id}","input":"what is the capital of France?"}'`}
        />
      ) : tts ? (
        <CopyBlock
          label="curl speech"
          code={`curl ${base}/audio/speech \\\n  -H 'content-type: application/json' \\\n  -d '{"model":"${id}","input":"hello from Edge"}' \\\n  --output speech.mp3`}
        />
      ) : stt ? (
        <CopyBlock
          label="curl transcriptions"
          code={`curl ${base}/audio/transcriptions \\\n  -F model=${id} \\\n  -F file=@audio.wav`}
        />
      ) : model.engine === "audio" ? (
        <CopyBlock
          label="curl chat with audio (stream)"
          code={`curl -N ${base}/chat/completions \\
  -H 'content-type: application/json' \\
  -d '{"model":"${id}","messages":[{"role":"user","content":[{"type":"text","text":"Describe this audio."},{"type":"input_audio","input_audio":{"data":"<base64 wav>","format":"wav"}}]}],"stream":true}'`}
        />
      ) : rerank ? (
        <CopyBlock
          label="curl rerank"
          code={`curl ${base}/rerank \\\n  -H 'content-type: application/json' \\\n  -d '{"model":"${id}","query":"What is the capital of France?","documents":["Berlin is in Germany.","Paris is the capital of France."],"top_n":1}'`}
        />
      ) : image ? (
        <CopyBlock
          label="curl image generation"
          code={`curl ${base}/images/generations \\\n  -H 'content-type: application/json' \\\n  -d '{"model":"${id}","prompt":"a red fox in snow","n":1}'`}
        />
      ) : (
        <CopyBlock
          label="curl chat (stream)"
          code={`curl -N ${base}/chat/completions \\\n  -H 'content-type: application/json' \\\n  -d '{"model":"${id}","messages":[{"role":"user","content":"hello"}],"stream":true}'`}
        />
      )}
      <CopyBlock label="list models" code={`curl ${base}/models`} />
      <CopyBlock
        label="processing progress"
        code={`curl ${base.replace(/\/v1$/, "")}/v1/progress
curl ${base.replace(/\/v1$/, "")}/v1/progress?model=${id}`}
      />
    </div>
  );
}

function CopyBlock({ label, code }: { label: string; code: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="overflow-hidden rounded-2xl bg-card shadow-[var(--shadow-border)]">
      <div className="flex items-center justify-between gap-2 px-4 py-2">
        <p className="font-mono text-xs tracking-wide text-muted-foreground uppercase">{label}</p>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label="Copy"
          onClick={async () => {
            if (await copyText(code)) {
              setCopied(true);
              window.setTimeout(() => setCopied(false), 1200);
            } else {
              toast.error("Couldn't copy — select the command and copy manually");
            }
          }}
        >
          {copied ? <Check /> : <Copy />}
        </Button>
      </div>
      <pre className="overflow-x-auto px-4 pb-4 font-mono text-xs leading-relaxed break-all whitespace-pre-wrap">
        {code}
      </pre>
    </div>
  );
}