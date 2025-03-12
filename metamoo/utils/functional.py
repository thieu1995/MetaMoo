#!/usr/bin/env python
# Created by "Thieu" at 22:11, 12/03/2025 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import ast


class ReturnVisitor(ast.NodeVisitor):
    def __init__(self):
        self.return_count = 0

    def visit_Return(self, node):
        if isinstance(node.value, (ast.Tuple, ast.List, ast.Set)):
            self.return_count = len(node.value.elts)
        elif isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'array':
                self.return_count = len(node.value.args[0].elts)
            else:
                self.return_count = 1
        else:
            self.return_count = 1
        self.generic_visit(node)
