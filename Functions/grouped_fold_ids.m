function f=grouped_fold_ids(X,g,seed)
% Identical feature vectors are kept together, including conflicting labels.
[~,first,id]=unique(X,'rows'); stratum=g(first); rng(seed,'twister'); tag=zeros(size(first));
for j=1:2
    a=find(stratum==j); a=a(randperm(numel(a))); tag(a)=mod(0:numel(a)-1,5)+1;
end
f=tag(id);
end
