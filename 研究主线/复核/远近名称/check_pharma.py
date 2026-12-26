"""All fifteen nonempty subsets of the SmolLM2 four-way case."""
from check_aircraft import exact_example, cli, ROOT, read, verify

def main():
    verify(ROOT/"冲突封存.json")
    g=read(ROOT/"冲突/conflict.json")["smol"]["pharmaceutical preparations"]
    [ix]=[a for a,*_ in g["bad"] if len(a)==4]
    rows=[tuple(g["contexts"][i]) for i in ix]
    result=exact_example(rows,"Pharmaceutical preparations","smol","16")
    print([(r["context"],r["source"],r["against"],r["value"]) for r in result["results"][-1]["evidence"]])
    return result

if __name__=="__main__":
    cli(main)
