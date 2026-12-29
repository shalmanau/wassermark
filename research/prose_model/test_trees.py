"""Small exact checks for the directed tree edits. No model or external corpus."""
from dataclasses import replace

from research.prose_model.trees import Node, descendants, moves, render, same_tree


def clause():
    return (
        Node("В","в","ADP","_",1,"case"),
        Node("школе","школа","NOUN","Case=Loc",3,"obl"),
        Node("она","она","PRON","Case=Nom",3,"nsubj"),
        Node("пела","петь","VERB","VerbForm=Fin",-1,"root"),
        Node(".",".","PUNCT","_",3,"punct"),
    )


def reorder(old, permutation):
    return tuple(replace(old[k],head=permutation.index(old[k].head) if old[k].head>=0 else -1)
                 for k in permutation)


def test_dependency_groups_move_together_and_inversion_is_flagged():
    old=clause()
    assert descendants(old,1)==(0,1)
    proposed={p:safe for p,safe,g in moves(old)}
    assert len(proposed)==6
    assert all(p.index(0)+1==p.index(1) and p[-1]==4 for p in proposed)
    order=(2,3,0,1,4)
    assert proposed[order] and not proposed[(3,2,0,1,4)]
    assert render(old,order)=="Она пела в школе."
    new=reorder(old,order)
    assert same_tree(old,new,order)
    for change in (dict(head=0),dict(feats="Case=Gen"),dict(rel="obj"),dict(lemma="другое")):
        assert not same_tree(old,(*new[:3],replace(new[3],**change),new[4]),order)


def test_focus_and_incomplete_tree():
    old=clause()
    focused=(*old[:2],replace(old[2],text="только"),*old[3:])
    assert len(list(moves(focused)))==1
    assert not same_tree(old,old[:-1],tuple(range(len(old))))


def test_coordinated_objects_keep_external_parent_and_internal_relation():
    old=(
        Node("Собирали","собирать","VERB","VerbForm=Fin",-1,"root"),
        Node("груши","груша","NOUN","Case=Acc",0,"obj"),
        Node("и","и","CCONJ","_",3,"cc"),
        Node("яблоки","яблоко","NOUN","Case=Acc",1,"conj"),
    )
    order=(0,3,2,1)
    assert (order,True,(1,3)) in list(moves(old))
    new=(old[0],replace(old[3],head=0,rel="obj"),old[2],replace(old[1],head=1,rel="conj"))
    assert not same_tree(old,new,order)
    assert same_tree(old,new,order,(1,3))
    assert not same_tree(old,(*new[:3],replace(new[3],head=0)),order,(1,3))


def test_pipeline_keeps_model_owner_alive():
    import weakref
    from research.prose_model.trees import TreeEditor
    class Owner:
        pipe=object()
    temporary=Owner()
    owner=weakref.ref(temporary)
    editor=TreeEditor(temporary)
    del temporary
    assert owner() is not None
    assert editor.pipe is owner().pipe
