"""Honor task stops after selection without changing the archived search.

Dream reveals only previously masked positions, so a fully resolved leading
prefix cannot change later. Stop only the selected trajectory, leaving all
candidate budgets, proxy scores and the winner unchanged. Generator frame
access is version-specific and guarded against missing archived state fields.
"""
def first_stop(text,stops):
    found=[text.find(stop) for stop in stops if stop and stop in text]
    return min(found) if found else None


def resolved_ids(ids,mask,eos_ids):
    result=[]
    for token in ids:
        if token==mask or token in eos_ids:break
        result.append(int(token))
    return result


def wrap_trajectory(iterator,progress,prompt_length,tokenizer,stops,mask,eos_ids,on_prefix=None):
    sent=None;started=False
    try:
        while True:
            if started and progress.selected_for_completion:
                frame=iterator.gi_frame
                if frame is not None:
                    local=frame.f_locals
                    if 'ids' not in local or 'result_at_end' not in local:
                        raise RuntimeError('Archived generator state contract changed')
                    prefix=resolved_ids(local['ids'][prompt_length:],mask,eos_ids)
                    text=tokenizer.decode(prefix,skip_special_tokens=True)
                    if on_prefix is not None:
                        on_prefix(text)
                    if first_stop(text,stops) is not None:
                        result=local['result_at_end']('resolved_task_stop')
                        result.update(generated_ids=prefix,output_tokens=len(prefix),
                                      generation_valid=True,termination='resolved_task_stop',
                                      task_stop_during_generation=True)
                        progress.result=result
                        return
            try:
                yielded=iterator.send(sent) if started else next(iterator)
            except StopIteration:return
            started=True
            sent=yield yielded
    finally:iterator.close()
