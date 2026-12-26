"""Self-contained counted text packets for OWA NatLang multi-query evidence."""
from dataclasses import dataclass
from hashlib import sha256
import string

LETTERS=string.ascii_uppercase
def header(text):
    return 'EV1 '+sha256(text.encode('utf8')).hexdigest()+'\n'


def line(part,i):
    a,b=part.span
    assert '\n' not in part.text
    return f'E {LETTERS[i]} {a} {b} {part.text}\n'


def indices(mask):
    while mask:
        bit=mask&-mask
        yield bit.bit_length()-1
        mask^=bit


def queryline(i,text,mask):
    return 'Q '+LETTERS[i]+' '+text+' |'+''.join(' '+LETTERS[j] for j in indices(mask))+'\n'


def total(ids,bs):
    return len(ids),len(bs)


def make(text,parts,queries,selections,duplicate=False):
    union=0
    rows=[]
    for m in selections:
        union|=m
        if duplicate:
            rows.extend(line(parts[i],i) for i in indices(m))
    if not duplicate:
        rows.extend(line(parts[i],i) for i in indices(union))
    rows.extend(queryline(i,q,selections[i]) for i,q in enumerate(queries))
    return header(text)+''.join(rows)


def decode(payload):
    """No original text or model. Repeated definitions are allowed iff identical."""
    rows=payload.splitlines()
    marker,fingerprint=rows[0].split()
    assert marker=='EV1' and len(fingerprint)==64
    sources={}
    questions=[]
    targets=[]
    for r in rows[1:]:
        if r.startswith('E '):
            _,k,a,b,s=r.split(' ',4)
            a,b=int(a),int(b)
            assert len(s)==b-a and (k not in sources or sources[k]==(a,b,s))
            sources[k]=(a,b,s)
        else:
            left,m=r.rsplit(' |',1)
            tag,k,q=left.split(' ',2)
            assert tag=='Q' and k==LETTERS[len(questions)]
            refs=m.split()
            assert refs==sorted(set(refs)) and all(k in sources for k in refs)
            questions.append(q)
            targets.append(tuple(LETTERS.index(r) for r in refs))
    return fingerprint,sources,questions,targets


class Cost:
    """For this tokenizer, every extra ' A'..' O' in a map is one token and
    two UTF-8 bytes. All packet predictions are checked by exact re-tokenization.
    """
    def __init__(self,text,parts,queries,tk):
        self.lines=tuple(line(p,i) for i,p in enumerate(parts))
        self.tok=[len(tk.encode(r,add_special_tokens=False).ids) for r in self.lines]
        self.nbytes=[len(r.encode('utf8')) for r in self.lines]
        base=header(text)+''.join(queryline(i,q,0) for i,q in enumerate(queries))
        self.fixed=(len(tk.encode(base,add_special_tokens=False).ids),len(base.encode('utf8')))
        self.memo={0:(0,0)}

    def evidence(self,mask):
        if mask not in self.memo:
            b=mask&-mask
            i=b.bit_length()-1
            x,y=self.evidence(mask^b)
            self.memo[mask]=x+self.tok[i],y+self.nbytes[i]
        return self.memo[mask]

    def packed(self,union,links):
        x,y=self.evidence(union)
        return x+links,y+2*links

    def estimate(self,selection,duplicate):
        x,y=self.fixed
        together=refs=0
        for mask in selection:
            if duplicate:
                a,b=self.evidence(mask)
                x+=a
                y+=b
            else:
                together|=mask
            refs+=mask.bit_count()
        a,b=self.packed(together,refs)
        return x+a,y+b


def check(text,parts,qs,masks,duplicate,cost,tk):
    packet=make(text,parts,qs,masks,duplicate)
    r=packet.encode('utf8')
    ids=tk.encode(packet,add_special_tokens=False).ids
    assert tk.decode(ids,skip_special_tokens=False)==packet
    size=total(ids,r)
    assert size==cost.estimate(masks,duplicate),(size,cost.estimate(masks,duplicate))
    digest,sources,questions,refs=decode(r.decode('utf8'))
    assert digest==sha256(text.encode('utf8')).hexdigest()
    assert tuple(questions)==tuple(qs) and tuple(sum(1<<i for i in m) for m in refs)==tuple(masks)
    for letter,(a,b,s) in sources.items():
        i=LETTERS.index(letter)
        assert parts[i].span==(a,b) and text[a:b]==s
    return size

