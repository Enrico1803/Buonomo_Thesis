"""
This code modifies the BDF of a Nastran code creating a second file with the following modifications:
    - All the CQUADR elements become CQUAD4
    - MID4 of PSHELL form is erased

Run: python make_common_deck.py uCRM-9_wingbox_coarse.bdf uCRM-9_wingbox_coarse_common.bdf
"""
import sys

src = sys.argv[1]   # path of the original bdf file
dst = sys.argv[2]   # path of the modified bdf file

n_quad = 0          # how many cquadr are converted in cquad4
n_mid4 = 0          # how many pshell are modified erasing MID4
pshell_line = 0     # 0 = outside PSHELL form; 1,2,3 = 1°,2°,3° row of PSHELL
out = []            # empty list

with open(src) as f:                        # opens the file given by src 
    for line in f:                          # line = each row of the original bdf file
        line = line.rstrip("\n")            # the last character of the row (\n) is erased
        card = line[:8].strip().upper()     # line[:8] extracts the first 8 characters of the line; strip erases the spaces in the row; upper converts all characters to uppercase
        # This line allows to identify the name of Nastran form
        if card == "CQUADR":
            line = "CQUAD4  " + line[8:]    # the initial line is modified keeping all the characters from the 9° on
            n_quad += 1
        if card.startswith("PSHELL"):
            pshell_line = 1
        elif pshell_line and line.startswith("*"):
            pshell_line += 1
            if pshell_line == 3:                        # In the 3° row of a PSHELL form we have Z1, Z2, MID4
                if line[40:56].strip():                 # In the Nastran large field each term occupies 16 characters
                    n_mid4 += 1
                line = line[:40]                        # Only the first 40 characters are kept and the rest is erased (41-56)
        else:
            pshell_line = 0
        out.append(line)

with open(dst, "w") as f:           # the new file is opened. w means write
    f.write("\n".join(out) + "\n")  # all the strings in the list are written and q \n is added between one string and the following

print(f"CQUADR converted in CQUAD4: {n_quad}")
print(f"PSHELL now doesn't have anymore MID4:    {n_mid4}")
