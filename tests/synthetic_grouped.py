"""Entirely fictional T-operation fixture; not based on any user's trades or pixels."""
from PIL import Image, ImageDraw, ImageFont


def fixture():
    cells = []
    def cell(text,x,y): cells.append(dict(text=text,x=x,y=y,height=.016,width=.08,confidence=1.0))
    cell('T操作',.12,.025);cell('2026-06',.15,.065)
    cell('方向/时间',.15,.11);cell('价格/数量',.46,.11);cell('金额',.72,.11);cell('税费',.91,.11)
    cell('示例甲',.12,.155)
    expected=[]
    for i,y in enumerate([.205,.295,.385,.475,.625,.715,.805]):
        if i==4:cell('示例乙',.12,.565)
        side='卖出' if i in {0,4} else '买入'
        price=round(11.11+i*.21,3);qty=100*(i+1);clock=f'10:{i+10:02}'
        cell(side,.14,y);cell(f'06-18 {clock}',.14,y+.026)
        cell(f'{price:.3f}',.46,y);cell(f'{qty:,}',.46,y+.026)
        cell(f'{price*qty:,.2f}',.72,y);cell('2.00',.91,y)
        expected.append(dict(date='2026-06-18',time=clock,code=None,name='示例甲' if i<4 else '示例乙',side=side,price=price,quantity=qty,record_type='未知'))
    cell('T汇总金额 99,999.00',.5,.92)
    return cells,expected


def image_bytes():
    import io
    image=Image.new('RGB',(1400,1800),'white');draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('/System/Library/Fonts/PingFang.ttc',27)
    for cell in fixture()[0]:
        draw.text((cell['x']*1400,cell['y']*1800),cell['text'],fill='black',font=font,anchor='mm')
    out=io.BytesIO();image.save(out,'PNG');return out.getvalue()
