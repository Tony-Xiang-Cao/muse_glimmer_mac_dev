"""34 programming problems with tests, and 59 STEM questions with one checkable answer (used by skills.py).

All of them were written for this check, so they can't be in anyone's training data. The tests were checked against
working solutions, empty ones and the buggy function below, and every STEM answer against a direct calculation."""

# (name, problem, tests): asserts for a Python reply, or ("sql", setup statements, expected rows) for a query
PY = " Reply with the complete code in one Python code block."
SQL = " Reply with one SQLite query in a single sql code block."

CODE = [
("balanced", "Write a Python function `is_balanced(s)` that returns True if every bracket in the string s (round, square and curly) is correctly matched and nested, ignoring all other characters, and False otherwise." + PY, """
assert is_balanced("a(b[c]{d})e") == True
assert is_balanced("([)]") == False
assert is_balanced("") == True
assert is_balanced("((") == False
assert is_balanced("}") == False
"""),
("roman", "Write a Python function `roman_to_int(s)` that converts a Roman numeral between I and MMMCMXCIX to an integer." + PY, """
for s, v in {"III": 3, "LVIII": 58, "MCMXCIV": 1994, "XLII": 42, "MMMCMXCIX": 3999, "IX": 9}.items(): assert roman_to_int(s) == v, s
"""),
("intervals", "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] lists in any order and returns the merged intervals sorted by start. Intervals that touch, such as [1, 4] and [4, 5], are merged. The input list and its items must not be modified." + PY, """
x = [[8, 10], [1, 3], [2, 6], [15, 18]]; y = [list(i) for i in x]
f = lambda v: [list(i) for i in merge_intervals(v)]
assert f(x) == [[1, 6], [8, 10], [15, 18]]; assert x == y
assert f([[1, 4], [4, 5]]) == [[1, 5]]; assert f([]) == []; assert f([[1, 10], [2, 3]]) == [[1, 10]]
"""),
("unique_substring", "Write a Python function `longest_unique(s)` that returns the length of the longest substring of s without repeating characters." + PY, """
for s, v in {"abcabcbb": 3, "bbbbb": 1, "pwwkew": 3, "": 0, "abba": 2, "tmmzuxt": 5}.items(): assert longest_unique(s) == v, s
"""),
("top_words", "Write a Python function `top_words(text, k)` that returns the k most frequent words in text as a list of (word, count) tuples. A word is a run of letters a-z, compared in lower case. Sort by count, highest first, then alphabetically." + PY, """
f = lambda t, k: [tuple(x) for x in top_words(t, k)]
assert f("The cat and the hat. The end, and a cat!", 3) == [("the", 3), ("and", 2), ("cat", 2)]
assert f("", 2) == []; assert f("b a", 5) == [("a", 1), ("b", 1)]
"""),
("spiral", "Write a Python function `spiral(matrix)` that returns the elements of a rectangular matrix (a list of rows) in clockwise spiral order, starting at the top left. An empty matrix gives an empty list." + PY, """
assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert spiral([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
assert spiral([[1], [2], [3]]) == [1, 2, 3]; assert spiral([[1, 2, 3]]) == [1, 2, 3]; assert spiral([]) == []
"""),
("lru", "Write a Python class `LRUCache` with `__init__(self, capacity)`, `get(self, key)` (returns the value, or -1 if the key is missing) and `put(self, key, value)`. When the cache is over capacity it evicts the least recently used key. Both get and put count as use." + PY, """
c = LRUCache(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1
c.put(3, 3); assert c.get(2) == -1; c.put(4, 4); assert c.get(1) == -1; assert c.get(3) == 3; assert c.get(4) == 4
c = LRUCache(2); c.put(1, 1); c.put(2, 2); c.put(1, 10); c.put(3, 3); assert c.get(1) == 10; assert c.get(2) == -1
"""),
("edit_distance", "Write a Python function `edit_distance(a, b)` that returns the Levenshtein distance between two strings." + PY, """
for a, b, v in [("kitten", "sitting", 3), ("", "abc", 3), ("intention", "execution", 5), ("same", "same", 0), ("ab", "ba", 2)]: assert edit_distance(a, b) == v
"""),
("rpn", "Write a Python function `eval_rpn(tokens)` that evaluates an integer expression in reverse Polish notation, given as a list of strings. The operators are + - * / and division truncates toward zero." + PY, """
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9; assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22; assert eval_rpn(["-7", "2", "/"]) == -3
"""),
("anagrams", "Write a Python function `group_anagrams(words)` that groups words that are anagrams of each other. Return a list of groups: each group sorted alphabetically, and the groups sorted by their first word." + PY, """
f = lambda w: [list(g) for g in group_anagrams(w)]
assert f(["eat", "tea", "tan", "ate", "nat", "bat"]) == [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]
assert f([]) == []; assert f([""]) == [[""]]
"""),
("islands", "Write a Python function `count_islands(grid)` where grid is a list of equal-length strings of '1' (land) and '0' (water). Return the number of islands, connecting land horizontally and vertically only." + PY, """
assert count_islands(["11000", "11000", "00100", "00011"]) == 3; assert count_islands(["111", "010", "111"]) == 1
assert count_islands([]) == 0; assert count_islands(["101", "010", "101"]) == 5
"""),
("coins", "Write a Python function `min_coins(coins, amount)` that returns the fewest coins that add up to amount, using each denomination as often as needed, or -1 if it is impossible." + PY, """
assert min_coins([1, 2, 5], 11) == 3; assert min_coins([2], 3) == -1; assert min_coins([1], 0) == 0; assert min_coins([186, 419, 83, 408], 6249) == 20
"""),
("calculator", "Write a Python function `calculate(expr)` that evaluates an arithmetic string with + - * / , parentheses, decimals, spaces and unary minus, with the usual precedence. Do not use eval or exec." + PY, """
for s, v in {"2 + 3 * 4": 14, "(2 + 3) * 4": 20, "-(3 - 5) * 2.5": 5, "8 / 4 / 2": 1, "2 * (3 + (4 - 1)) / 3": 4, "10 - 2 - 3": 5, "3 * -2": -6}.items(): assert abs(calculate(s) - v) < 1e-9, s
"""),
("duration", "Write a Python function `parse_duration(s)` that converts strings such as '1h30m15s', '2d' or '45m' to a number of seconds (units d, h, m, s, each at most once and in that order, with whole numbers). Raise ValueError for anything else, including an empty string." + PY, """
for s, v in {"1h30m15s": 5415, "2d": 172800, "45m": 2700, "1d1s": 86401, "90s": 90}.items(): assert parse_duration(s) == v, s
for bad in ("", "5x", "h5", "10", "1h 5"):
    try: parse_duration(bad)
    except ValueError: continue
    raise AssertionError(bad)
"""),
("topological", "Write a Python function `topo_sort(n, edges)` for a directed graph with nodes 0 to n-1, where each edge (a, b) means a must come before b. Return any valid order as a list of all n nodes, or an empty list if there is a cycle." + PY, """
def ok(n, e):
    r = topo_sort(n, e); p = {v: i for i, v in enumerate(r)}; return sorted(r) == list(range(n)) and all(p[a] < p[b] for a, b in e)
assert ok(4, [(0, 1), (0, 2), (1, 3), (2, 3)]); assert ok(3, []); assert ok(6, [(5, 0), (5, 2), (4, 0), (4, 1), (2, 3), (3, 1)])
assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) == []; assert topo_sort(2, [(0, 1), (1, 0)]) == []
"""),
("sliding_median", "Write a Python function `sliding_median(nums, k)` that returns the median of every window of k consecutive numbers, as a list. For even k the median is the mean of the two middle values." + PY, """
f = lambda a, k: [float(x) for x in sliding_median(a, k)]
assert f([1, 3, -1, -3, 5, 3, 6, 7], 3) == [1, -1, -1, 3, 5, 6]; assert f([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]; assert f([5], 1) == [5]
"""),
("next_permutation", "Write a Python function `next_permutation(nums)` that returns a new list with the next permutation of nums in lexicographic order, or the sorted list if nums is the last permutation. Do not modify nums." + PY, """
for a, b in [([1, 2, 3], [1, 3, 2]), ([3, 2, 1], [1, 2, 3]), ([1, 1, 5], [1, 5, 1]), ([1, 3, 2], [2, 1, 3]), ([1], [1])]:
    c = list(a); assert next_permutation(a) == b; assert a == c
"""),
("flatten", "Write a Python function `flatten(d, sep='.')` that flattens nested dictionaries into one dictionary whose keys are the paths joined with sep. An empty nested dictionary is kept as an empty dictionary value." + PY, """
assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}
assert flatten({"a": {}}) == {"a": {}}; assert flatten({"x": {"y": 1}}, sep="/") == {"x/y": 1}; assert flatten({}) == {}
"""),
("min_window", "Write a Python function `min_window(s, t)` that returns the shortest substring of s that contains every character of t, counting duplicates, or an empty string if there is none." + PY, """
assert min_window("ADOBECODEBANC", "ABC") == "BANC"; assert min_window("a", "aa") == ""; assert min_window("a", "a") == "a"; assert min_window("aa", "aa") == "aa"
"""),
("histogram", "Write a Python function `largest_rectangle(heights)` that returns the area of the largest rectangle that fits under a histogram with bars of width 1." + PY, """
for h, v in [([2, 1, 5, 6, 2, 3], 10), ([2, 4], 4), ([], 0), ([1, 1, 1, 1], 4), ([6, 2, 5, 4, 5, 1, 6], 12)]: assert largest_rectangle(h) == v
"""),
("rain", "Write a Python function `trapped_water(heights)` that returns how many units of rain water an elevation map with bars of width 1 can hold." + PY, """
assert trapped_water([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6; assert trapped_water([4, 2, 0, 3, 2, 5]) == 9; assert trapped_water([]) == 0
"""),
("decode", "Write a Python function `decode(s)` that expands strings such as '3[a2[c]]' to 'accaccacc': k[text] means text repeated k times, and brackets can be nested." + PY, """
for s, v in {"3[a2[c]]": "accaccacc", "2[abc]3[cd]ef": "abcabccdcdcdef", "10[x]": "x" * 10, "abc": "abc"}.items(): assert decode(s) == v, s
"""),
("dijkstra", "Write a Python function `shortest(graph, start)` where graph maps each node to a dictionary of neighbour to positive edge weight. Return a dictionary with the shortest distance from start to every node that can be reached, including start itself. Leave out nodes that cannot be reached." + PY, """
assert dict(shortest({"A": {"B": 1, "C": 4}, "B": {"C": 2, "D": 6}, "C": {"D": 3}, "D": {}}, "A")) == {"A": 0, "B": 1, "C": 3, "D": 6}
assert dict(shortest({"A": {}, "B": {"A": 1}}, "A")) == {"A": 0}
"""),
("business_days", "Write a Python function `add_business_days(date, n, holidays)` where date is a 'YYYY-MM-DD' string, n is zero or more, and holidays is a list of 'YYYY-MM-DD' strings. Return the date n business days after date in the same format, skipping Saturdays, Sundays and holidays. With n = 0 return date unchanged." + PY, """
assert add_business_days("2026-12-18", 1, []) == "2026-12-21"; assert add_business_days("2026-12-23", 2, ["2026-12-25"]) == "2026-12-28"
assert add_business_days("2026-01-05", 5, []) == "2026-01-12"; assert add_business_days("2026-01-03", 0, []) == "2026-01-03"
"""),
("csv_line", "Write a Python function `parse_csv_line(line)` that splits one CSV line into a list of fields without using the csv module. A field may be wrapped in double quotes; inside quotes, commas are ordinary text and two double quotes in a row mean one double quote. An empty line gives a list with one empty string." + PY, '''
assert parse_csv_line('a,"b,c",d') == ["a", "b,c", "d"]; assert parse_csv_line('"he said ""hi""",2') == ['he said "hi"', "2"]
assert parse_csv_line("a,,b") == ["a", "", "b"]; assert parse_csv_line("") == [""]; assert parse_csv_line("a,") == ["a", ""]
'''),
("glob", "Write a Python function `glob_match(pattern, s)` that returns True if pattern matches the whole string s, where * matches any run of characters (including none) and ? matches exactly one character. Do not use fnmatch or re." + PY, """
for p, s, v in [("*.py", "main.py", True), ("a?c", "abc", True), ("a?c", "ac", False), ("*a*b", "xxaYYb", True), ("", "", True), ("*", "", True), ("a*b*c", "aXXbYYcZ", False)]: assert bool(glob_match(p, s)) == v, (p, s)
"""),
("template", "Write a Python function `render(template, values)` that replaces every {{name}} in template with str(values[name]). Spaces inside the braces are allowed, as in {{ name }}. Placeholders whose name is not in values stay exactly as written, and inserted values are not expanded again." + PY, """
assert render("Hi {{name}}, you are {{ age }}.", {"name": "Ana", "age": 30}) == "Hi Ana, you are 30."
assert render("{{x}} {{y}}", {"x": 1}) == "1 {{y}}"; assert render("{{a}}", {"a": "{{b}}", "b": "no"}) == "{{b}}"
"""),
("fix_search", """This Python function should return the index of target in the sorted list nums, or -1 if it is missing, but it has bugs:

def binary_search(nums, target):
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            lo = mid
        else:
            hi = mid - 1
    return -1

Fix it.""" + PY, """
for n in range(0, 12):
    a = [3 * i for i in range(n)]
    for i, v in enumerate(a): assert binary_search(a, v) == i
    for v in (-1, 1, 3 * n + 5): assert binary_search(a, v) == -1
"""),
("balances", "Write a Python function `final_balances(ops)` where ops is a list of strings such as 'deposit ann 50', 'withdraw ann 20' and 'transfer ann bob 10'. Accounts start at 0 and exist from their first mention. A withdrawal or transfer that would make a balance negative is ignored. Return a dictionary from name to balance for every account mentioned." + PY, """
assert dict(final_balances(["deposit ann 50", "withdraw ann 20", "transfer ann bob 10"])) == {"ann": 20, "bob": 10}
assert dict(final_balances(["withdraw zed 5"])) == {"zed": 0}; assert dict(final_balances(["deposit a 5", "transfer a b 9"])) == {"a": 5, "b": 0}
"""),
("rooms", "Write a Python function `min_rooms(meetings)` that returns the fewest rooms needed for a list of (start, end) meetings. A meeting that starts exactly when another ends can use the same room." + PY, """
assert min_rooms([(0, 30), (5, 10), (15, 20)]) == 2; assert min_rooms([(7, 10), (2, 4)]) == 1; assert min_rooms([(1, 5), (5, 8)]) == 1; assert min_rooms([]) == 0
"""),
("next_greater", "Write a Python function `next_greater(nums)` that treats nums as circular and returns, for each item, the first greater value found going forward (wrapping around at the end), or -1 if there is none." + PY, """
assert next_greater([1, 2, 1]) == [2, -1, 2]; assert next_greater([1, 2, 3, 4, 3]) == [2, 3, 4, -1, 4]; assert next_greater([]) == []; assert next_greater([5, 5]) == [-1, -1]
"""),
("sql_top_earner", "An SQLite table employees(id, name, dept, salary) holds one row per employee. Write a query that returns two columns, dept and name: the highest-paid employee of each department. If several share the top salary, return only the alphabetically first name. Sort by dept." + SQL, ("sql", [
    "create table employees(id integer, name text, dept text, salary integer)",
    "insert into employees values (1,'Zoe','eng',150),(2,'Adam','eng',150),(3,'Bo','eng',90),(4,'Cy','ops',70),(5,'Di','ops',80)"], [("eng", "Adam"), ("ops", "Di")])),
("sql_no_orders", "SQLite tables: customers(id, name) and orders(id, customer_id, total). Write a query that returns the names of customers who have never placed an order, in alphabetical order." + SQL, ("sql", [
    "create table customers(id integer, name text)", "create table orders(id integer, customer_id integer, total real)",
    "insert into customers values (1,'Ann'),(2,'Bob'),(3,'Cat'),(4,'Abe')", "insert into orders values (1,1,10),(2,3,20),(3,null,5)"], [("Abe",), ("Bob",)])),
("sql_months", "An SQLite table orders(id, total, day) stores day as 'YYYY-MM-DD' text. Write a query that returns the month as 'YYYY-MM' and that month's summed total, only for months whose sum is over 100, sorted by month." + SQL, ("sql", [
    "create table orders(id integer, total real, day text)",
    "insert into orders values (1,60,'2026-01-05'),(2,50,'2026-01-20'),(3,100,'2026-02-01'),(4,300,'2025-12-31')"], [("2025-12", 300.0), ("2026-01", 110.0)])),
]

# (subject, question, answer): a number, (number, tolerance), or a pattern the answer must match
ANSWER = " End your reply with a line of the form: Answer: <answer>"
STEM = [
("math", "Solve for x: 3(x - 4) + 5 = 2x + 9.", 16),
("math", "What is the sum of all integers from 1 to 200 that are divisible by 3 but not by 5?", 5268),
("math", "Two fair six-sided dice are rolled. What is the probability that the sum is at least 9?", 10 / 36),
("math", "Let f(x) = x^2 * e^(3x). What is f'(1)? Give a decimal number rounded to two places.", 100.43),
("math", "Evaluate the definite integral of 3x^2 - 4x + 1 from x = 0 to x = 2.", 2),
("math", "What is the determinant of the 3x3 matrix with rows (2, 1, 3), (0, -1, 4) and (1, 2, 0)?", -9),
("math", "What is the remainder when 7^100 is divided by 13?", 9),
("math", "How many distinct arrangements are there of the letters in the word BALLOON?", 1260),
("math", "You invest $2,000 at 5% interest, compounded annually. What is the balance in dollars after 3 years, to the cent?", 2315.25),
("math", "A train leaves a station at 60 mph. A second train leaves the same station 1.5 hours later at 90 mph in the same direction. How many hours after the second train leaves does it catch the first?", 3),
("math", "What is the sum of the squares of the roots of 2x^2 - 7x + 3 = 0? Give a decimal number.", 9.25),
("math", "What is the area of a triangle with sides 13, 14 and 15?", 84),
("math", "What is the sum of the infinite geometric series 12 + 8 + 16/3 + ...?", 36),
("math", "In a class of 30 students, 18 play soccer, 15 play basketball and 7 play both. How many play neither?", 4),
("math", "On average, how many rolls of a fair six-sided die does it take to see all six faces at least once? Give a decimal number rounded to one place.", 14.7),
("math", "Solve for x: log2(x) + log2(x - 2) = 3.", 4),
("math", "How many positive divisors does 360 have?", 24),
("math", "What is the smallest positive integer n such that n! ends in exactly 6 zeros?", 25),
("math", "How many pairs of integers (x, y) satisfy |x| + |y| <= 5?", 61),
("math", "A bag holds 5 red and 4 blue balls. Three are drawn without replacement. What is the probability that exactly two are red?", 10 / 21),
("math", "In how many ways can a 2 by 10 board be completely covered with 2 by 1 dominoes?", 89),
("math", "What are the last two digits of 3^2026?", 29),
("math", "What is the larger eigenvalue of the 2x2 matrix with rows (4, 1) and (2, 3)?", 5),
("math", "What is the limit of (1 - cos(3x)) / x^2 as x approaches 0? Give a decimal number.", 4.5),
("math", "For the curve x^2 + xy + y^2 = 7, what is dy/dx at the point (1, 2)? Give a decimal number.", -0.8),
("math", "The region under y = x^2 from x = 0 to x = 1 is rotated about the x-axis. What is the volume? Give a decimal number rounded to three places.", 0.628),
("physics", "A ball is dropped from rest at a height of 45 m. Taking g = 10 m/s^2 and ignoring air resistance, how many seconds does it take to reach the ground?", 3),
("physics", "A 1,200 kg car accelerates uniformly from rest to 20 m/s in 8 seconds. What is the net force on it, in newtons?", 3000),
("physics", "A 6 ohm and a 3 ohm resistor are in parallel, and that pair is in series with a 4 ohm resistor across a 12 V battery. What current, in amperes, does the battery supply?", 2),
("physics", "What is the wavelength, in metres, of a 100 MHz radio wave? Use c = 3 x 10^8 m/s.", 3),
("physics", "200 g of water at 80 degrees C is mixed with 300 g of water at 20 degrees C, with no heat lost. What is the final temperature in degrees C?", 44),
("physics", "A projectile is launched at 20 m/s at 30 degrees above the horizontal. Taking g = 10 m/s^2, what maximum height does it reach, in metres?", 5),
("physics", "A radioactive isotope has a half-life of 8 days. How many grams of an 80 g sample are left after 24 days?", 10),
("physics", "A 2 kg cart moving at 6 m/s hits a stationary 4 kg cart and they stick together. What is their speed afterwards, in m/s?", 2),
("physics", "An object is 15 cm in front of a converging lens with a focal length of 10 cm. How far from the lens is the image, in cm?", 30),
("physics", "How much energy, in joules, is stored in a 100 microfarad capacitor charged to 20 V?", 0.02),
("physics", "If the radius of a satellite's circular orbit is made 4 times larger, by what factor does its orbital period increase?", 8),
("physics", "A block slides down a frictionless incline of 30 degrees. Taking g = 9.8 m/s^2, what is its acceleration in m/s^2?", 4.9),
("chemistry", "What is the molar mass of calcium hydroxide, Ca(OH)2, in g/mol, to one decimal place?", (74.1, 0.15)),
("chemistry", "What is the pH of a 0.001 M solution of HCl?", 3),
("chemistry", "Propane, C3H8, burns completely in oxygen. In the equation balanced with the smallest whole numbers, what is the coefficient of O2?", 5),
("chemistry", "How many moles are in 88 g of carbon dioxide? Use a molar mass of 44 g/mol.", 2),
("chemistry", "What is the oxidation state of manganese in potassium permanganate, KMnO4? Give only the number, with its sign.", 7),
("chemistry", "How many neutrons are in an atom of uranium-238?", 146),
("chemistry", "How many grams of water form when 4 g of hydrogen gas burns completely in excess oxygen? Use H = 1 and O = 16.", 36),
("chemistry", "How many millilitres of 0.5 M NaOH are needed to neutralise 25 mL of 1.0 M H2SO4 completely?", 100),
("biology", "Two parents are both heterozygous (Aa) for a recessive trait. What percentage of their children, on average, show the recessive trait?", 25),
("biology", "A DNA template strand reads 3'-TACGGA-5'. Write the mRNA transcribed from it, from 5' to 3', letters only.", r"^\W*(5\W*)?AUG\W?CCU\W*(3\W*)?$"),
("biology", "How many chromosomes are in a normal human sperm cell?", 23),
("biology", "In a double-stranded DNA sample, 30% of the bases are adenine. What percentage are cytosine?", 20),
("biology", "Which organelle makes most of a eukaryotic cell's ATP by aerobic respiration? Name only the organelle.", r"mitochondri"),
("biology", "One parent has blood type AB and the other has type O. What is the probability, as a percentage, that their child has type A?", 50),
("computing", "What is the binary number 101101 in decimal?", 45),
("computing", "What is the hexadecimal number 2F in decimal?", 47),
("computing", "What does this Python code print? print([i * i for i in range(10) if i % 3 == 0][-1])", 81),
("computing", "How many edges does a complete graph with 8 vertices have?", 28),
("computing", "What does this Python code print? x = [1, 2, 3]; y = x; y.append(4); print(len(x))", 4),
("computing", "What is the smallest number of bits that can represent 1,000 distinct values?", 10),
("computing", "What does this Python code print? print(sum(int(d) for d in str(2 ** 15)))", 26),
]
