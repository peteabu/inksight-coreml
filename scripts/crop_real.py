from PIL import Image, ImageOps
import os
R = os.path.join(os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work')), 'realtest')
crops = {
 'about672599.jpg': None,
 'about': ('20210423_About672599.jpg', (180, 160, 1700, 570), True),
 'digits-672599': ('20210423_About672599.jpg', (340, 760, 1530, 1280), True),
 'cafe-Be': ('2016_366_246_On_the_cafe_door__29128501790_.jpg', (224, 637, 345, 722), False),
 'cafe-happy': ('2016_366_246_On_the_cafe_door__29128501790_.jpg', (400, 630, 715, 795), False),
 'cafe-sunshine': ('2016_366_246_On_the_cafe_door__29128501790_.jpg', (236, 843, 676, 965), False),
 'letter-Dear': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (60, 806, 430, 950), False),
 'letter-Denver': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (455, 480, 910, 645), False),
 'letter-Colorado': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (1008, 467, 1490, 645), False),
 'letter-true': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (1235, 1075, 1480, 1232), False),
 'letter-story': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (5, 1316, 385, 1480), False),
 'letter-made': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (381, 1697, 765, 1835), False),
 'letter-impossible': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (812, 1660, 1455, 1872), False),
 'letter-ideas': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (20, 2150, 305, 2265), False),
 'letter-will': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (400, 2100, 615, 2265), False),
 'letter-recognized': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (0, 2340, 485, 2505), False),
 'letter-then': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (975, 2280, 1195, 2455), False),
 'letter-universally': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (885, 2100, 1495, 2335), False),
 'letter-failors': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (485, 2505, 935, 2705), False),
 'letter-James': ('9009-letter_from_James_Hopper_to_Judge_Ben_B_Lindsey.jpg', (675, 2800, 1065, 2968), False),
 'alpha-ABCDE': ('Unedited_nums_and_alphabet1.jpg', (440, 180, 855, 315), False),
 'alpha-12345': ('Unedited_nums_and_alphabet1.jpg', (1015, 170, 1385, 290), False),
 'alpha-1213141516': ('Unedited_nums_and_alphabet1.jpg', (930, 415, 1435, 525), False),
}
sheet = []
for name, v in crops.items():
    if v is None: continue
    f, box, invert = v
    im = Image.open(f'{R}/raw/{f}').convert('RGB').crop(box)
    if invert: im = ImageOps.invert(im)   # light-on-dark photo -> dark ink on light
    im.save(f'{R}/words/{name}.png'); sheet.append(im)
W = 1200; y = 0; h = sum(int(i.height * 300 / i.width) + 10 for i in sheet)
out = Image.new('RGB', (310 * 4, 400 * 6), 'gray')
for k, im in enumerate(sheet):
    t = im.copy(); t.thumbnail((300, 390)); out.paste(t, ((k % 4) * 310, (k // 4) * 400))
out.save(f'{R}/crops_sheet.png')
