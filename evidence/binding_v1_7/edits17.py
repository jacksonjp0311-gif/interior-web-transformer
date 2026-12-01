"""Fixed postselection writer edit diagnostic on development contexts; no parameter update or candidate choice."""
import json
from pathlib import Path
import torch
from native17 import acquire,web_batch,append

@torch.inference_mode()
def run(web,configs,selected,panel,dest):
    book=panel["candidates"]
    names=list(dict.fromkeys(["historical","novelty","plain","delta","writer_only","combined",selected]))
    subset={name:configs[name] for name in names}
    forms=("A","change1","change2")
    with (dest/"development_edits.jsonl").open("x",encoding="utf8",newline="\n") as sink:
        for ctx in panel["contexts"][:2]:
            banks=acquire(web,subset,ctx,forms)
            jobs=[dict(id=(name,f,q),cfg=name,bank=bank,ids=ids,candidates=book)
                  for (name,f),bank in banks.items() for q,ids in enumerate(ctx["queries"])]
            outputs=web_batch(web,subset,jobs,True)
            for name in names:
                for j,form in enumerate(forms[1:]):
                    for q in (0,1):
                        before,old_read=outputs[name,"A",q]
                        after,new_read=outputs[name,form,q]
                        append(sink,dict(context=ctx["context_id"],model=name,changed_key=j,query=q,
                             old_target=ctx["form"]["A"]["answers"][q],target=ctx["form"][form]["answers"][q],
                             original_changed_value=ctx["form"]["A"]["answers"][j],replacement=ctx["form"][form]["answers"][j],
                             candidates=book,before=before,after=after,
                             bank_edit_norm=float((banks[name,form]-banks[name,"A"]).norm()),
                             read_edit_norm=float((new_read-old_read).norm())))
            print(json.dumps(dict(stage="development_edit_controls",context=ctx["context_id"])),flush=True)
